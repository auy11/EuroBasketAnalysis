"""Paths and constants. Run commands from the repository root."""

from pathlib import Path

ROOT = Path.cwd()
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

COMPETITIONS = {"euroleague": "EuroLeague", "eurocup": "EuroCup"}
SEED = 42
VALID_SEASON = 2023  # 2023 means the 2023-24 season
TEST_FROM = 2024
MIN_RADIUS = 100  # cm, see data.add_geometry
