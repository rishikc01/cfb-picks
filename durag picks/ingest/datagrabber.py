"""
CFBD Data Ingest Pipeline — 2025 Season
Fetches: games/schedules, team stats, team talent composite,
         betting lines, advanced metrics (PPA, adjusted team stats)
Outputs: CSV files to data/2025/raw/
"""


import os
import time
import logging
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Any
from dotenv import load_dotenv

import cfbd
from cfbd.rest import ApiException


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

YEAR = 2025
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / str(YEAR) / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

RATE_LIMIT_DELAY = 0.5   
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0       


def get_client() -> cfbd.ApiClient:
    token = os.environ.get("CFBD_API_KEY")
    if not token:
        raise EnvironmentError("CFBD_API_KEY environment variable not set.")
    config = cfbd.Configuration(access_token=token)
    return cfbd.ApiClient(config)


def safe_call(fn: Callable, *args, **kwargs) -> Any:
    """Call an API function with retry logic and rate limiting."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = fn(*args, **kwargs)
            time.sleep(RATE_LIMIT_DELAY)
            return result
        except ApiException as e:
            if e.status == 429:
                wait = RETRY_BACKOFF ** attempt
                log.warning(f"Rate limited. Waiting {wait}s before retry {attempt}/{MAX_RETRIES}…")
                time.sleep(wait)
            else:
                log.error(f"API error on attempt {attempt}: {e}")
                if attempt == MAX_RETRIES:
                    raise
        except Exception as e:
            log.error(f"Unexpected error on attempt {attempt}: {e}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(RETRY_BACKOFF)


def to_csv(records: list, filename: str):
    """Convert a list of cfbd model objects (or dicts) to a CSV."""
    if not records:
        log.warning(f"No records returned for {filename} — skipping.")
        return

    rows = [r.to_dict() if hasattr(r, "to_dict") else r for r in records]
    df = pd.DataFrame(rows)

    for col in df.columns:
        if df[col].apply(lambda x: isinstance(x, (dict, list))).any():
            df[col] = df[col].apply(lambda x: str(x) if isinstance(x, (dict, list)) else x)

    path = RAW_DIR / filename
    df.to_csv(path, index=False)
    log.info(f"✓  Saved {len(df):>5} rows → {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")

def ingest_games(client: cfbd.ApiClient):
    """Games & schedules for every week of the 2025 season (regular + postseason).

    Fetches all games without division filtering — home_classification is often
    None in API responses even for FBS teams. FBS filtering is handled downstream
    in the processing layer using conference/team lookups.
    """
    log.info("Fetching games & schedules…")
    api = cfbd.GamesApi(client)

    all_games = []
    for season_type in ("regular", "postseason"):
        games = safe_call(api.get_games, year=YEAR, season_type=season_type)
        if games:
            all_games.extend(games)
            log.info(f"  {season_type}: {len(games)} games")

    to_csv(all_games, "games.csv")


def ingest_team_season_stats(client: cfbd.ApiClient):
    """Aggregate team stats for the full 2025 season."""
    log.info("Fetching team season stats…")
    api = cfbd.StatsApi(client)
    stats = safe_call(api.get_team_stats, year=YEAR)
    to_csv(stats, "team_stats.csv")


def ingest_talent(client: cfbd.ApiClient):
    """Team talent composite ratings (247Sports composite)."""
    log.info("Fetching team talent composite…")
    api = cfbd.TeamsApi(client)
    talent = safe_call(api.get_talent, year=YEAR)
    to_csv(talent, "team_talent.csv")


def ingest_betting_lines(client: cfbd.ApiClient):
    """Betting lines / spreads for all 2025 games."""
    log.info("Fetching betting lines…")
    api = cfbd.BettingApi(client)

    lines = safe_call(api.get_lines, year=YEAR)
    if not lines:
        log.warning("No betting lines returned.")
        return

    rows = []
    for game in lines:
        game_dict = game.to_dict()
        provider_lines = game_dict.pop("lines", []) or []
        if not provider_lines:
            rows.append(game_dict)  # keep game row even with no lines
        for line in provider_lines:
            rows.append({**game_dict, **line})

    df = pd.DataFrame(rows)
    path = RAW_DIR / "betting_lines.csv"
    df.to_csv(path, index=False)
    log.info(f"✓  Saved {len(df):>5} rows → {path}")


def ingest_ppa_by_game(client: cfbd.ApiClient):
    """Predicted Points Added (PPA) aggregated by team per game."""
    log.info("Fetching PPA by game (team)…")
    api = cfbd.MetricsApi(client)
    ppa = safe_call(api.get_predicted_points_added_by_game, year=YEAR)
    to_csv(ppa, "ppa_by_game.csv")


def ingest_ppa_by_team_season(client: cfbd.ApiClient):
    """Season-level PPA by team."""
    log.info("Fetching PPA by team (season)…")
    api = cfbd.MetricsApi(client)
    ppa = safe_call(api.get_predicted_points_added_by_team, year=YEAR)
    to_csv(ppa, "ppa_by_team_season.csv")





def ingest_pregame_win_prob(client: cfbd.ApiClient):
    """Pregame win probabilities — useful feature for ATS models."""
    log.info("Fetching pregame win probabilities…")
    api = cfbd.MetricsApi(client)
    probs = safe_call(api.get_pregame_win_probabilities, year=YEAR)
    to_csv(probs, "pregame_win_prob.csv")


PIPELINE: list[tuple[str, Callable]] = [
    ("games",                  ingest_games),
    ("team_stats",             ingest_team_season_stats),
    ("talent",                 ingest_talent),
    ("betting_lines",          ingest_betting_lines),
    ("ppa_by_game",            ingest_ppa_by_game),
    ("ppa_by_team_season",     ingest_ppa_by_team_season),
("pregame_win_prob",       ingest_pregame_win_prob),
]


def run(steps: list[str] | None = None):
    """
    Run the full pipeline, or a subset of named steps.

    Example — run only games and lines:
        python cfbd_ingest.py --steps games betting_lines
    """
    log.info(f"Starting CFBD ingest pipeline — {YEAR} season")
    log.info(f"Output directory: {RAW_DIR}")

    with get_client() as client:
        for name, fn in PIPELINE:
            if steps and name not in steps:
                log.info(f"Skipping: {name}")
                continue
            try:
                fn(client)
            except Exception as e:
                log.error(f"Failed to ingest '{name}': {e}")
                continue

    log.info("Pipeline complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CFBD ingest pipeline — 2025 season")
    parser.add_argument(
        "--steps",
        nargs="*",
        choices=[name for name, _ in PIPELINE],
        help="Run only specific steps (default: all). "
             f"Choices: {[n for n, _ in PIPELINE]}",
    )
    args = parser.parse_args()
    run(steps=args.steps)