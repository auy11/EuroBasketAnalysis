"""Load raw shot files and build a leakage-free shot table."""

import numpy as np
import pandas as pd

from .config import COMPETITIONS, MIN_RADIUS, RAW

COLUMNS = [
    "game_point_id", "game_id", "season_code", "team_id", "player_id", "player",
    "action_id", "points", "coord_x", "coord_y", "minute",
]


def add_geometry(shots: pd.DataFrame) -> pd.DataFrame:
    """Distance and angle from the basket, in centimetres and radians.

    Made shots are logged closer to the rim than missed ones (and every dunk in the data
    is a make). Everything inside MIN_RADIUS is therefore one bucket, so the model cannot
    read the outcome from the exact spot.
    """
    out = shots.copy()
    radius = np.hypot(out["coord_x"], out["coord_y"])
    at_rim = radius < MIN_RADIUS
    out["distance"] = radius.clip(lower=MIN_RADIUS)
    angle = np.arctan2(out["coord_x"].abs(), out["coord_y"])
    out["angle"] = np.where(at_rim, 0.0, angle)
    return out


def clean(raw: pd.DataFrame, competition: str) -> pd.DataFrame:
    """Keep field-goal attempts only and derive the target.

    The fastbreak, second_chance and points_off_turnover flags are dropped on purpose:
    they are set almost only on made shots (about 99.9% make rate), so they leak the target.
    The shot-type label (dunk, layup) is dropped for the same reason.
    """
    shots = raw[raw["action_id"] != "FTM"].copy()
    for col in ["player_id", "team_id", "action_id", "player"]:
        shots[col] = shots[col].astype(str).str.strip()
    shots["competition"] = competition
    shots["season"] = shots["season_code"].str[1:].astype(int)
    shots["made"] = (shots["points"] > 0).astype(int)
    shots["value"] = np.where(shots["action_id"].str.startswith("3"), 3, 2)
    shots = add_geometry(shots)
    return shots.drop(columns=["action_id", "points", "season_code"])


def load_shots() -> pd.DataFrame:
    frames = []
    for key, name in COMPETITIONS.items():
        path = RAW / f"{key}_points.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. See data/README.md.")
        raw = pd.read_csv(path, usecols=COLUMNS, low_memory=False)
        frames.append(clean(raw.drop_duplicates("game_point_id"), name))
    return pd.concat(frames, ignore_index=True)
