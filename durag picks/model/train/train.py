"""
Walk-forward training & validation for the ATS margin prediction model.

Approach
--------
For each week N in the season:
    1. Train a fresh Ridge regression on all completed games from weeks < N
    2. Predict margins for week N
    3. Score against actual results (MAE, RMSE) and against historical
       betting lines (ATS accuracy) when available

This mirrors exactly how the model will be used live: train on everything
known so far, predict the upcoming week, repeat.

Usage
-----
    python model/train/train.py --season 2025
    python model/train/train.py --season 2025 --start-week 3
"""

import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model.features.config import processed_dir, raw_dir, ROOT
from model.features.build_features import build_all_weeks, simulate_week

log = logging.getLogger(__name__)

FEATURE_COLS = [
    "talent_diff",
    "ppa_off_diff",
    "ppa_def_diff",
    "pt_diff_diff",
    "win_prob_home",
    "home_field",
    "talent_x_alpha",
    "metrics_x_1malpha",
]

TARGET_COL = "actual_margin"


# Betting lines loader as a test

def _load_consensus_spreads(season: int) -> pd.DataFrame:
    """
    Loads betting_lines.csv and reduces to one consensus spread per game
    by averaging across all providers. Spread convention: negative = home
    favored (matches CFBD's spread sign convention).

    Returns DataFrame: game_id, spread
    """
    path = raw_dir(season) / "betting_lines.csv"
    if not path.exists():
        log.warning("No betting_lines.csv found — ATS backtest will be skipped.")
        return pd.DataFrame(columns=["game_id", "spread"])

    df = pd.read_csv(path)
    df = df.rename(columns={"id": "game_id"})


    if "spread" not in df.columns or "game_id" not in df.columns:
        log.warning("betting_lines.csv missing expected columns — ATS backtest skipped.")
        return pd.DataFrame(columns=["game_id", "spread"])

    consensus = (
        df.dropna(subset=["spread"])
          .groupby("game_id")["spread"]
          .mean()
          .reset_index()
    )
    return consensus



def _prepare_design_matrix(df: pd.DataFrame, fit_medians: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Fill NaNs in feature columns with medians (computed on training data only
    to avoid leakage). Returns (filled_df, medians_used) so the same medians
    can be reused at prediction time.
    """
    df = df.copy()
    medians = fit_medians or {}

    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = np.nan
        if fit_medians is None:
            med = df[col].median()
            medians[col] = med if not np.isnan(med) else 0.0
        df[col] = df[col].fillna(medians[col])

    return df, medians


# ── Walk-forward training ──────────────────────────────────────────────────────

def walk_forward_validate(
    season: int,
    start_week: int = 1,
    end_week: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    For each week from `start_week` to `end_week`, train on all prior
    completed games and predict/score the target week.

    Returns a DataFrame of per-game predictions with columns:
        game_id, week, home_team, away_team,
        predicted_margin, actual_margin, abs_error,
        spread, ats_pick_correct (NaN if no spread available)
    """
    full = build_all_weeks(season, save=False)
    if full.empty:
        raise RuntimeError("No features available — run build_features.py first.")

    spreads = _load_consensus_spreads(season)
    weeks = sorted(full["week"].unique())
    if end_week is not None:
        weeks = [w for w in weeks if w <= end_week]
    weeks = [w for w in weeks if w >= start_week]

    all_results = []

    for target_week in weeks:
        train_df = full[(full["week"] < target_week) & full[TARGET_COL].notna()]
        test_df  = full[(full["week"] == target_week) & full[TARGET_COL].notna()]

        if len(train_df) < 10 or test_df.empty:
            log.info(f"Week {target_week}: insufficient data (train={len(train_df)}, test={len(test_df)}) — skipping.")
            continue

        X_train, medians = _prepare_design_matrix(train_df[FEATURE_COLS])
        y_train = train_df[TARGET_COL].values

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=10.0)),
        ])
        model.fit(X_train, y_train)

        X_test, _ = _prepare_design_matrix(test_df[FEATURE_COLS], fit_medians=medians)
        preds = model.predict(X_test)

        week_results = test_df[["game_id", "week", "home_team", "away_team", TARGET_COL]].copy()
        week_results["predicted_margin"] = preds
        week_results["abs_error"] = (week_results["predicted_margin"] - week_results[TARGET_COL]).abs()
        week_results["sq_error"]  = (week_results["predicted_margin"] - week_results[TARGET_COL]) ** 2

        week_results = week_results.merge(spreads, on="game_id", how="left")

        # ATS scoring: pick "home" if predicted_margin > -spread, else "away"
        # spread is negative when home favored (CFBD convention), so the
        # implied home cover line is: home_margin_needed = -spread
        def _ats_correct(row):
            if pd.isna(row["spread"]):
                return np.nan
            implied_home_margin = -row["spread"]
            pred_pick_home = row["predicted_margin"] > implied_home_margin
            actual_home_covered = row[TARGET_COL] > implied_home_margin
            # Push (exact push on the number) — exclude from accuracy
            if row[TARGET_COL] == implied_home_margin:
                return np.nan
            return float(pred_pick_home == actual_home_covered)

        week_results["ats_correct"] = week_results.apply(_ats_correct, axis=1)

        all_results.append(week_results)

        if verbose:
            mae  = week_results["abs_error"].mean()
            rmse = np.sqrt(week_results["sq_error"].mean())
            ats  = week_results["ats_correct"].mean()
            ats_n = week_results["ats_correct"].notna().sum()
            ats_str = f"{ats:.1%} (n={ats_n})" if ats_n > 0 else "n/a (no lines)"
            log.info(
                f"Week {target_week:>2}: MAE={mae:5.2f}  RMSE={rmse:5.2f}  ATS={ats_str}  (train_n={len(train_df)})"
            )

    if not all_results:
        raise RuntimeError("No weeks produced results — check data availability.")

    results = pd.concat(all_results, ignore_index=True)

    if verbose:
        overall_mae  = results["abs_error"].mean()
        overall_rmse = np.sqrt(results["sq_error"].mean())
        overall_ats  = results["ats_correct"].mean()
        overall_ats_n = results["ats_correct"].notna().sum()
        log.info("─" * 60)
        log.info(f"OVERALL: MAE={overall_mae:.2f}  RMSE={overall_rmse:.2f}  "
                  f"ATS={overall_ats:.1%} (n={overall_ats_n})")

    return results


# ── Final model training (for live predictions) ────────────────────────────────

def train_final_model(season: int, save_path: Path | None = None) -> Pipeline:
    """
    Trains on ALL completed games in `season` and saves the fitted model +
    imputation medians for use in live prediction (predict.py).
    """
    full = build_all_weeks(season, save=False)
    train_df = full[full[TARGET_COL].notna()]

    X, medians = _prepare_design_matrix(train_df[FEATURE_COLS])
    y = train_df[TARGET_COL].values

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10.0)),
    ])
    model.fit(X, y)

    save_path = save_path or (processed_dir(season) / "model.joblib")
    joblib.dump({"model": model, "medians": medians, "features": FEATURE_COLS}, save_path)
    log.info(f"Saved trained model → {save_path}  (trained on {len(train_df)} games)")

    # Print learned coefficients for interpretability
    ridge = model.named_steps["ridge"]
    log.info("Learned feature weights (standardized scale):")
    for feat, coef in sorted(zip(FEATURE_COLS, ridge.coef_), key=lambda x: -abs(x[1])):
        log.info(f"  {feat:<22} {coef:+.3f}")

    return model


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Train & validate the ATS margin model")
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument("--start-week", type=int, default=1)
    parser.add_argument("--end-week", type=int, default=None)
    parser.add_argument(
        "--save-final", action="store_true",
        help="Also train a final model on the full season and save it for predict.py"
    )
    args = parser.parse_args()

    results = walk_forward_validate(
        season=args.season,
        start_week=args.start_week,
        end_week=args.end_week,
    )

    out_path = processed_dir(args.season) / "walk_forward_results.csv"
    results.to_csv(out_path, index=False)
    log.info(f"Saved per-game results → {out_path}")

    if args.save_final:
        train_final_model(args.season)