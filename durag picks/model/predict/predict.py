"""
predict.py — Generate ATS picks for a given week.

Importable API
--------------
from model.predict.predict import generate_picks

picks = generate_picks(
    week=7,
    season=2026,
    spreads={
        401888123: -3.5,   # game_id → spread (negative = home favored)
        401888124: 7.0,
        ...
    }
)

# picks is a list of dicts, one per game with a spread provided:
# {
#   "game_id":          401888123,
#   "home_team":        "Alabama",
#   "away_team":        "Georgia",
#   "predicted_margin": 5.2,        # positive = home wins by this much
#   "spread":           -3.5,       # competition's line
#   "implied_margin":   3.5,        # what home needs to cover
#   "edge":             1.7,        # predicted_margin - implied_margin
#   "pick":             "Alabama",  # team we're taking
#   "pick_side":        "home",
# }

Spread sign convention
----------------------
Negative spread = home team is favored.
    spread = -3.5  →  home must win by more than 3.5 to cover
    spread = +7.0  →  away is favored; home covers by losing by fewer than 7

This matches CFBD's convention and most sportsbooks.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model.features.build_features import simulate_week
from model.features.config import processed_dir
from model.train.train import _prepare_design_matrix, FEATURE_COLS

log = logging.getLogger(__name__)


# ── Core prediction function ──────────────────────────────────────────────────

def generate_picks(
    week: int,
    season: int,
    spreads: dict[int, float],
    model_season: Optional[int] = None,
    min_edge: float = 0.0,
) -> list[dict]:
    """
    Generate ATS picks for all games in `week` of `season` that have a
    spread provided.

    Parameters
    ----------
    week         : Target week to predict (e.g. 7).
    season       : Season to predict (e.g. 2026).
    spreads      : Dict mapping game_id (int) → spread (float).
                   Spread sign: negative = home favored.
                   Get game_ids from simulate_week() or your schedule data.
    model_season : Which season's trained model to load. Defaults to `season`.
                   Useful when predicting week 1 of 2026 using a model trained
                   on all of 2025 (pass model_season=2025).
    min_edge     : Minimum absolute edge (in points) to include in results.
                   Default 0.0 returns all games with a spread. Set to e.g.
                   3.0 to only return games where the model disagrees with
                   the line by 3+ points.

    Returns
    -------
    List of pick dicts sorted by abs(edge) descending (biggest edges first).
    Only games present in both the feature set AND the spreads dict are returned.
    """
    model_season = model_season or season

    # ── Load trained model ────────────────────────────────────────────────────
    model_path = processed_dir(model_season) / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model found at {model_path}. "
            f"Run: python model/train/train.py --season {model_season} --save-final"
        )

    bundle = joblib.load(model_path)
    model   = bundle["model"]
    medians = bundle["medians"]
    saved_features = bundle.get("features", FEATURE_COLS)

    # Warn if feature set has drifted from what the model was trained on
    if saved_features != FEATURE_COLS:
        log.warning(
            f"Model was trained with features {saved_features} but "
            f"FEATURE_COLS is now {FEATURE_COLS}. Using saved feature list."
        )
    features = saved_features

    # ── Build features for target week ────────────────────────────────────────
    # include_actuals=False since results aren't in yet for live prediction
    feat_df = simulate_week(
        target_week=week,
        season=season,
        include_actuals=False,
    )

    if feat_df.empty:
        log.warning(f"No games found for week={week} season={season}.")
        return []

    # ── Filter to games we have spreads for ───────────────────────────────────
    feat_df = feat_df[feat_df["game_id"].isin(spreads)].copy()
    if feat_df.empty:
        log.warning(
            f"None of the {len(spreads)} provided game_ids matched week {week} "
            f"games. Check that game_ids come from the right season/week."
        )
        return []

    # ── Predict ───────────────────────────────────────────────────────────────
    # Reuse training medians for imputation so feature distribution is consistent
    X, _ = _prepare_design_matrix(feat_df[features], fit_medians=medians)
    predicted_margins = model.predict(X)

    # ── Build output ──────────────────────────────────────────────────────────
    picks = []
    for i, (_, row) in enumerate(feat_df.iterrows()):
        gid            = int(row["game_id"])
        spread         = spreads[gid]
        pred_margin    = float(predicted_margins[i])
        implied_margin = -spread   # what home needs to win by to cover

        edge = pred_margin - implied_margin  # positive = lean home, negative = lean away

        if abs(edge) < min_edge:
            continue

        if edge > 0:
            pick      = row["home_team"]
            pick_side = "home"
        else:
            pick      = row["away_team"]
            pick_side = "away"

        picks.append({
            "game_id":          gid,
            "home_team":        row["home_team"],
            "away_team":        row["away_team"],
            "predicted_margin": round(pred_margin, 2),
            "spread":           spread,
            "implied_margin":   round(implied_margin, 2),
            "edge":             round(edge, 2),
            "pick":             pick,
            "pick_side":        pick_side,
        })

    # Sort by largest edge first
    picks.sort(key=lambda x: abs(x["edge"]), reverse=True)

    log.info(
        f"Generated {len(picks)} pick(s) for week={week} season={season} "
        f"(model trained on {model_season})"
    )
    return picks


# ── Schedule helper ───────────────────────────────────────────────────────────

def get_week_schedule(week: int, season: int) -> pd.DataFrame:
    """
    Returns a DataFrame of all FBS-vs-FBS games scheduled for the given
    week, with game_id, home_team, and away_team.

    Use this to look up game_ids before building your spreads dict:

        schedule = get_week_schedule(7, 2026)
        print(schedule.to_string(index=False))

        # Then build spreads dict:
        spreads = {
            401888123: -3.5,
            401888124: 7.0,
        }
        picks = generate_picks(7, 2026, spreads)
    """
    feat_df = simulate_week(target_week=week, season=season, include_actuals=False)
    if feat_df.empty:
        return pd.DataFrame(columns=["game_id", "home_team", "away_team"])
    return feat_df[["game_id", "home_team", "away_team"]].reset_index(drop=True)


# ── Pretty printer ────────────────────────────────────────────────────────────

def print_picks(picks: list[dict]) -> None:
    """Print picks in a clean readable format."""
    if not picks:
        print("No picks generated.")
        return

    print(f"\n{'─'*62}")
    print(f"  {'MATCHUP':<30} {'PRED':>6}  {'SPREAD':>7}  {'EDGE':>6}  PICK")
    print(f"{'─'*62}")
    for p in picks:
        matchup = f"{p['home_team']} vs {p['away_team']}"
        if len(matchup) > 30:
            matchup = matchup[:27] + "..."
        spread_str = f"{p['spread']:+.1f}"
        edge_str   = f"{p['edge']:+.1f}"
        pred_str   = f"{p['predicted_margin']:+.1f}"
        side_tag   = "← HOME" if p["pick_side"] == "home" else "← AWAY"
        print(f"  {matchup:<30} {pred_str:>6}  {spread_str:>7}  {edge_str:>6}  {p['pick']} {side_tag}")
    print(f"{'─'*62}\n")


# ── Example usage (run directly for a quick test) ─────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    # Example: preview week 7 schedule and generate mock picks
    import argparse
    parser = argparse.ArgumentParser(description="Preview schedule or generate picks")
    parser.add_argument("--week",   type=int, required=True)
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument("--model-season", type=int, default=None,
                        help="Season whose trained model to use (default: same as --season)")
    args = parser.parse_args()

    print(f"\nSchedule for week {args.week}, {args.season} season:")
    schedule = get_week_schedule(args.week, args.season)
    print(schedule.to_string(index=False))
    print(f"\nTo generate picks, call generate_picks() with a spreads dict keyed on game_id.")