"""
Feature builder for the ATS margin prediction model.

Core idea
---------
Everything flows through simulate_week(target_week, season), which builds
one feature row per game in target_week using ONLY data from prior weeks.
This lets you replay any point in the season — including week 0/1 where
only talent data exists — without any lookahead leakage.

Feature set per game
---------------------
talent_diff          : home_talent − away_talent  (247 composite)
ppa_off_diff         : rolling avg home offense PPA − away offense PPA
ppa_def_diff         : rolling avg away defense PPA − home defense PPA  (lower = better D)
pt_diff_diff         : rolling avg home point_diff − away point_diff
win_prob_home        : pregame market win probability for home team
home_field           : 1.0 always (let the model learn HFA weight)
alpha                : blend weight toward talent this week
talent_x_alpha       : talent_diff * alpha  (interaction term)
metrics_x_1malpha    : ppa composite * (1-alpha)  (interaction term)

Target
------
actual_margin        : home_points − away_points  (only in training rows)
"""

import ast
import logging
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path so model.config resolves regardless of cwd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model.features.config import (
    BLEND_CUTOFF,
    FBS_CONFERENCES,
    HOME_FIELD_PRIOR,
    MIN_GAMES_FOR_METRICS,
    ROLLING_WINDOW,
    processed_dir,
    raw_dir,
)

log = logging.getLogger(__name__)


# ── Blend weight ──────────────────────────────────────────────────────────────

def alpha(week: int, cutoff: int = BLEND_CUTOFF) -> float:
    """
    Talent blend weight for a given week.
    α = 1 at week 0 (pure talent), linearly falls to 0 at `cutoff`.
    """
    return float(max(0.0, 1.0 - week / cutoff))


# ── Data loaders ──────────────────────────────────────────────────────────────

def _load_games(season: int) -> pd.DataFrame:
    path = raw_dir(season) / "games.csv"
    df = pd.read_csv(path)
    df = df.rename(columns={
        "seasonType": "season_type",
        "neutralSite": "neutral_site",
        "homePoints": "home_points",
        "awayPoints": "away_points",
        "homeConference": "home_conference",
        "awayConference": "away_conference",
        "homeTeam": "home_team",
        "awayTeam": "away_team",
    })

    df = df[df["season_type"] == "regular"].copy()

    # Keep only games where BOTH teams are in an FBS conference.
    # (An OR here lets FCS-vs-FBS games slip through — e.g. Florida State
    # vs East Texas A&M — which then poison talent_diff with NaN/median
    # imputation since the FCS side has no talent composite.)
    fbs_mask = (
        df["home_conference"].isin(FBS_CONFERENCES) &
        df["away_conference"].isin(FBS_CONFERENCES)
    )
    df = df[fbs_mask].copy()

    df["actual_margin"] = df["home_points"] - df["away_points"]
    df["completed"] = df["completed"].astype(bool)
    return df[["id", "week", "home_team", "away_team",
               "home_conference", "away_conference",
               "neutral_site", "home_points", "away_points",
               "actual_margin", "completed"]]

def _load_talent(season: int) -> pd.Series:
    """Returns team → talent score for the season."""
    path = raw_dir(season) / "team_talent.csv"
    df = pd.read_csv(path)
    if "year" in df.columns and "team" in df.columns:
        df = df.rename(columns={"year": "season"})
    return df[["team", "talent"]].set_index("team")["talent"]


def _load_ppa(season: int) -> pd.DataFrame:
    """
    Loads ppa_by_game.csv and unpacks the stringified offense/defense dicts.

    Resulting columns:
      game_id, week, team, opponent,
      off_overall, off_passing, off_rushing,
      def_overall, def_passing, def_rushing
    """
    path = raw_dir(season) / "ppa_by_game.csv"
    df = pd.read_csv(path)
    df = df.rename(columns={"gameId": "game_id"})

    def _unpack(col_series: pd.Series, prefix: str) -> pd.DataFrame:
        """Parse a column of stringified dicts into flat columns."""
        parsed = col_series.apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else (x if isinstance(x, dict) else {})
        )
        unpacked = pd.json_normalize(parsed)
        unpacked.columns = [f"{prefix}_{c}" for c in unpacked.columns]
        return unpacked

    off = _unpack(df["offense"], "off")
    def_ = _unpack(df["defense"], "def")

    result = pd.concat([
        df[["game_id", "week", "team", "opponent"]].reset_index(drop=True),
        off[["off_overall", "off_passing", "off_rushing"]].reset_index(drop=True),
        def_[["def_overall", "def_passing", "def_rushing"]].reset_index(drop=True),
    ], axis=1)

    return result


def _load_win_prob(season: int) -> pd.DataFrame:
    """Returns game_id → home_win_probability."""
    path = raw_dir(season) / "pregame_win_prob.csv"
    df = pd.read_csv(path)
    df = df.rename(columns={
        "gameId": "game_id",
        "homeTeam": "home_team",
        "awayTeam": "away_team",
        "homeWinProbability": "home_win_probability",
    })
    return df[["game_id", "home_team", "away_team", "home_win_probability", "week"]]


# ── Rolling metric builder ────────────────────────────────────────────────────

def _build_rolling_metrics(
    ppa: pd.DataFrame,
    games: pd.DataFrame,
    prior_to_week: int,
    window: int = ROLLING_WINDOW,
) -> dict[str, dict]:
    """
    For each team, compute rolling averages of offensive and defensive PPA
    using only games completed before `prior_to_week`.

    Returns dict: team_name → {off_overall, off_passing, off_rushing,
                                def_overall, def_passing, def_rushing,
                                pt_diff,  games_played}
    """
    # Games completed strictly before the target week
    completed_ids = set(
        games.loc[(games["week"] < prior_to_week) & (games["completed"]), "id"]
    )
    hist = ppa[ppa["game_id"].isin(completed_ids)].copy()

    # Point differential per team per game
    pt_diff_map: dict[str, list] = {}
    for _, row in games[games["id"].isin(completed_ids)].iterrows():
        margin = row["actual_margin"]
        pt_diff_map.setdefault(row["home_team"], []).append(float(margin))
        pt_diff_map.setdefault(row["away_team"], []).append(float(-margin))

    metrics: dict[str, dict] = {}
    for team, grp in hist.groupby("team"):
        # Take the most recent `window` games
        recent = grp.sort_values("week").tail(window)
        n = len(recent)
        pt_diffs = pt_diff_map.get(team, [])
        metrics[team] = {
            "off_overall":  recent["off_overall"].mean(),
            "off_passing":  recent["off_passing"].mean(),
            "off_rushing":  recent["off_rushing"].mean(),
            "def_overall":  recent["def_overall"].mean(),
            "def_passing":  recent["def_passing"].mean(),
            "def_rushing":  recent["def_rushing"].mean(),
            "pt_diff":      float(np.mean(pt_diffs[-window:])) if pt_diffs else 0.0,
            "games_played": n,
        }
    return metrics


# ── Main feature builder ──────────────────────────────────────────────────────

def simulate_week(
    target_week: int,
    season: int,
    include_actuals: bool = True,
) -> pd.DataFrame:
    """
    Build a feature DataFrame for every game in `target_week` of `season`,
    using ONLY data from weeks strictly before `target_week`.

    Parameters
    ----------
    target_week    : Week number to generate predictions for.
    season         : CFB season year (e.g. 2025).
    include_actuals: If True, attach actual_margin column (for training).
                     Set False for live prediction where results aren't in yet.

    Returns
    -------
    DataFrame with one row per game, columns:
        game_id, week, home_team, away_team,
        talent_diff, ppa_off_diff, ppa_def_diff, pt_diff_diff,
        win_prob_home, home_field, neutral_site,
        alpha, talent_x_alpha, metrics_x_1malpha,
        metrics_available,
        [actual_margin]  ← only if include_actuals=True and games are completed
    """
    log.info(f"Building features for season={season} week={target_week}")

    # Load raw data
    games    = _load_games(season)
    talent   = _load_talent(season)
    ppa      = _load_ppa(season)
    win_prob = _load_win_prob(season)

    # Games in the target week
    target_games = games[games["week"] == target_week].copy()
    if target_games.empty:
        log.warning(f"No games found for week {target_week} of {season}.")
        return pd.DataFrame()

    # Rolling metrics from all prior weeks
    rolling = _build_rolling_metrics(ppa, games, prior_to_week=target_week)

    # Win probability lookup: game_id → home_win_prob
    wp_lookup = (
        win_prob[win_prob["week"] == target_week]
        .set_index("game_id")["home_win_probability"]
        .to_dict()
    )

    a = alpha(target_week)
    rows = []

    for _, game in target_games.iterrows():
        home = game["home_team"]
        away = game["away_team"]
        gid  = game["id"]

        # ── Talent features ──────────────────────────────────────────────────
        home_talent = talent.get(home, np.nan)
        away_talent = talent.get(away, np.nan)
        talent_diff = (
            home_talent - away_talent
            if not (np.isnan(home_talent) or np.isnan(away_talent))
            else np.nan
        )

        # ── Rolling metric features ──────────────────────────────────────────
        hm = rolling.get(home, {})
        am = rolling.get(away, {})

        home_games = hm.get("games_played", 0)
        away_games = am.get("games_played", 0)
        metrics_available = (
            home_games >= MIN_GAMES_FOR_METRICS and
            away_games >= MIN_GAMES_FOR_METRICS
        )

        # Offensive PPA differential (home offense − away offense)
        ppa_off_diff = (
            hm.get("off_overall", np.nan) - am.get("off_overall", np.nan)
            if metrics_available else np.nan
        )

        # Defensive PPA differential: lower def_overall = better defense
        # We flip sign so positive = home team has better D
        ppa_def_diff = (
            am.get("def_overall", np.nan) - hm.get("def_overall", np.nan)
            if metrics_available else np.nan
        )

        # Point differential differential
        pt_diff_diff = (
            hm.get("pt_diff", np.nan) - am.get("pt_diff", np.nan)
            if metrics_available else np.nan
        )

        # ── Composite metrics signal ─────────────────────────────────────────
        # Simple equal-weight composite: off edge + def edge + pt_diff edge
        if metrics_available and not any(
            np.isnan(v) for v in [ppa_off_diff, ppa_def_diff, pt_diff_diff]
        ):
            # Normalise pt_diff to a similar scale as PPA (~0–0.5)
            metrics_composite = ppa_off_diff + ppa_def_diff + (pt_diff_diff / 20.0)
        else:
            metrics_composite = np.nan

        # ── Win probability ──────────────────────────────────────────────────
        win_prob_home = wp_lookup.get(gid, np.nan)

        # ── Blend interaction terms ──────────────────────────────────────────
        talent_x_alpha = talent_diff * a if not np.isnan(talent_diff) else np.nan
        metrics_x_1malpha = (
            metrics_composite * (1.0 - a)
            if metrics_composite is not np.nan and not np.isnan(metrics_composite)
            else np.nan
        )

        row = {
            "game_id":            gid,
            "week":               target_week,
            "season":             season,
            "home_team":          home,
            "away_team":          away,
            "neutral_site":       bool(game["neutral_site"]),
            # Raw features
            "talent_diff":        talent_diff,
            "ppa_off_diff":       ppa_off_diff,
            "ppa_def_diff":       ppa_def_diff,
            "pt_diff_diff":       pt_diff_diff,
            "win_prob_home":      win_prob_home,
            "home_field":         0.0 if game["neutral_site"] else 1.0,
            # Blend
            "alpha":              a,
            "talent_x_alpha":     talent_x_alpha,
            "metrics_x_1malpha":  metrics_x_1malpha,
            "metrics_available":  metrics_available,
        }

        if include_actuals and game["completed"]:
            row["actual_margin"] = game["actual_margin"]

        rows.append(row)

    df = pd.DataFrame(rows)
    log.info(
        f"  Built {len(df)} rows — "
        f"{df['metrics_available'].sum()} with metrics, "
        f"{df['metrics_available'].eq(False).sum()} talent-only"
    )
    return df


# ── Full-season feature build ─────────────────────────────────────────────────

def build_all_weeks(season: int, save: bool = True) -> pd.DataFrame:
    """
    Build features for every week in the season and optionally save to
    data/{season}/processed/features.csv.

    Use this to generate the full training dataset.
    """
    games  = _load_games(season)
    weeks  = sorted(games["week"].unique())

    all_frames = []
    for w in weeks:
        df = simulate_week(target_week=w, season=season, include_actuals=True)
        if not df.empty:
            all_frames.append(df)

    if not all_frames:
        log.error("No features built — check your raw data.")
        return pd.DataFrame()

    full = pd.concat(all_frames, ignore_index=True)

    if save:
        out = processed_dir(season) / "features.csv"
        full.to_csv(out, index=False)
        log.info(f"Saved full feature set → {out}  ({len(full)} rows)")

    return full


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Build model features")
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument(
        "--week", type=int, default=None,
        help="Single week to build (default: all weeks)"
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="Print output instead of saving to CSV"
    )
    args = parser.parse_args()

    if args.week is not None:
        df = simulate_week(args.week, args.season)
        print(df.to_string())
    else:
        df = build_all_weeks(args.season, save=not args.no_save)
        print(f"\nShape: {df.shape}")
        print(df.head(10).to_string())