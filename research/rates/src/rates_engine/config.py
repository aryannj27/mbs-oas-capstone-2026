"""Rates-engine paths and run settings."""
from dataclasses import dataclass
from datetime import date
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
TERMINAL = 50.0
CURVE_LIMIT = 30.0
STEPS_PER_YEAR = 12
FACTORS = 3


@dataclass(frozen=True)
class Config:
    data_dir: Path = ROOT / "data"
    cache_dir: Path = PACKAGE / "cache"
    valuation_date: date = date(2026, 8, 31)
    history_start: date = date(2026, 5, 1)
    shock_seed: int = 20261123
    shock_pairs: int = 50_000
    calibration_pairs: int = 5_000
    validation_pairs: int = 5_000
    workers: int = 5
    batch_pairs: int = 250
