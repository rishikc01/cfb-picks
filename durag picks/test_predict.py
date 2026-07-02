# test_predict.py  — drop this in your durag picks/ root and run it
import sys
sys.path.insert(0, ".")

import pandas as pd
from model.predict.predict import generate_picks, get_week_schedule, print_picks
from model.features.config import raw_dir

# Step 1: pull the week 7 schedule
week, season = 7, 2025
print(f"=== Week {week} Schedule ===")
schedule = get_week_schedule(week, season)
print(schedule.to_string(index=False))

# Step 2: load historical spreads from betting_lines.csv as a stand-in
lines = pd.read_csv(raw_dir(season) / "betting_lines.csv")
lines = lines.rename(columns={"id": "game_id"})
week7_lines = (
    lines[lines["week"] == week]
    .dropna(subset=["spread"])
    .groupby("game_id")["spread"]
    .mean()
    .to_dict()
)
print(f"\nFound spreads for {len(week7_lines)} week {week} games")

# Step 3: generate picks
picks = generate_picks(
    week=week,
    season=season,
    spreads=week7_lines,
    min_edge=0.0,   # show everything for the smoke test
)
print_picks(picks)