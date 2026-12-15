"""Project-wide constants and paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

TEAM = "SEA"
FIRST_SEASON = 1999  # first season of nflverse play-by-play
LAST_COMPLETE_SEASON = 2025  # 2026 is in progress as of project start (2026-12)
