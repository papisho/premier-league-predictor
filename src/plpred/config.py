from __future__ import annotations

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "pl.duckdb"
PREDICTIONS_DIR = DATA_DIR / "predictions"
PREDICTION_LOG = PREDICTIONS_DIR / "log.csv"
MODELS_DIR = ROOT / "models_store"
SITE_DIR = ROOT / "site"

FIRST_SEASON_START = 2000  # 2000-01: first season with match stats on football-data.co.uk

HTTP_HEADERS = {"User-Agent": "pl-predictor/0.1 (personal research project)"}


def season_start_year(d: date) -> int:
    """EPL seasons start in August; Jan-Jul dates belong to the season that began the previous year."""
    return d.year if d.month >= 8 else d.year - 1


def current_season_start(today: date | None = None) -> int:
    return season_start_year(today or date.today())


def season_code(start_year: int) -> str:
    """2026 -> '2627' (football-data.co.uk URL format)."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    """2026 -> '2026-27'."""
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def all_seasons(today: date | None = None) -> list[int]:
    return list(range(FIRST_SEASON_START, current_season_start(today) + 1))


def ensure_dirs() -> None:
    for d in (RAW_DIR, PREDICTIONS_DIR, MODELS_DIR, SITE_DIR):
        d.mkdir(parents=True, exist_ok=True)
