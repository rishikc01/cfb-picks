"""
Central config for the ATS picks model.
Tweak these values here — everything else reads from this file.
"""
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parents[2]
DATA_DIR  = ROOT / "data"

def raw_dir(season: int) -> Path:
    return DATA_DIR / str(season) / "raw"

def processed_dir(season: int) -> Path:
    p = DATA_DIR / str(season) / "processed"
    p.mkdir(parents=True, exist_ok=True)
    return p

# ── Blend parameters ──────────────────────────────────────────────────────────
# α(week) = max(0, 1 - week / BLEND_CUTOFF)
# At week 0  → α = 1.0  (pure talent)
# At week 6  → α = 0.4  (60% metrics, 40% talent)
# At week 10+ → α = 0.0 (pure metrics)
BLEND_CUTOFF: int = 10

# ── Rolling window ────────────────────────────────────────────────────────────
# How many prior games to average PPA and point-diff over
ROLLING_WINDOW: int = 4

# ── FBS conferences (used to filter games) ────────────────────────────────────
FBS_CONFERENCES = {
    "SEC", "Big Ten", "Big 12", "ACC",
    "Sun Belt", "American Athletic", "Mountain West",
    "Conference USA", "Mid-American", "Pac-12",
    "Independent",
}

# ── Home field advantage prior (points) ───────────────────────────────────────
# Used as a feature — not baked into the model intercept
HOME_FIELD_PRIOR: float = 2.5

# ── Minimum games played before metrics are trusted ───────────────────────────
MIN_GAMES_FOR_METRICS: int = 2