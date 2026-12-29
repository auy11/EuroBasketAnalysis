"""Shared loading and saving."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import COMPETITIONS, FIGURES, RAW, TABLES  # noqa: E402


def load(kind: str) -> pd.DataFrame:
    """Both competitions' files of one kind: header, box_score or players."""
    frames = []
    for key, name in COMPETITIONS.items():
        d = pd.read_csv(RAW / f"{key}_{kind}.csv", low_memory=False)
        for col in d.columns.intersection(["game_id", "player_id", "team_id", "season_code"]):
            d[col] = d[col].astype(str).str.strip()
        frames.append(d.assign(competition=name))
    d = pd.concat(frames, ignore_index=True)
    return d.assign(season=d["season_code"].str[1:].astype(int))


def save(table: pd.DataFrame, name: str, index: bool = False):
    TABLES.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(TABLES / name, index=index)
    print(f"\n== {name}\n{table.round(3).to_string(index=index)}")


def figure(name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=160, facecolor="white")
    plt.close()
