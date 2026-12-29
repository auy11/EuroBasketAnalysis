"""Turn play-by-play events into possessions and minute-by-minute game states."""

import pandas as pd

from ..config import COMPETITIONS, PROCESSED, RAW

MADE = {"2FGM", "3FGM", "LAYUPMD", "DUNK"}
ATTEMPT = MADE | {"2FGA", "3FGA", "LAYUPATT", "2FGAB", "3FGAB"}
OFFENCE = ATTEMPT | {"TO", "O", "FTM", "FTA"}
COLUMNS = ["game_id", "number_of_play", "team_id", "play_type", "minute", "points_a", "points_b"]


def game_possessions(plays: list[tuple]) -> list[dict]:
    """plays: (team, play_type, minute) in order, for one game.

    A possession belongs to the team doing an offensive action and ends when the other
    team does one. Offensive rebounds therefore stay inside the same possession.
    """
    out, cur, previous_end = [], None, "period start"
    for team, kind, minute in plays:
        if kind == "ST":
            previous_end = "steal"
        elif kind == "D":
            previous_end = "defensive rebound"
        if kind not in OFFENCE:
            continue
        if cur is None or team != cur["team_id"]:
            if cur:
                out.append(cur)
                if cur["last_made"]:
                    previous_end = "opponent score"
            cur = {"team_id": team, "start": previous_end, "minute": minute, "points": 0,
                   "off_rebound": False, "turnover": False, "three": False, "free_throws": False,
                   "last_made": False}
            previous_end = "other"
        if team != cur["team_id"]:
            continue
        value = {"3FGM": 3, "FTM": 1}.get(kind, 2 if kind in MADE else 0)
        cur["points"] += value
        cur["last_made"] = value > 0
        cur["off_rebound"] |= kind == "O"
        cur["turnover"] |= kind == "TO"
        cur["three"] |= kind.startswith("3")
        cur["free_throws"] |= kind.startswith("FT")
    if cur:
        out.append(cur)
    return out


def minute_states(g: pd.DataFrame) -> pd.DataFrame:
    """Score after each regulation minute (1-39). Minute 40 would give the result away."""
    score = g[["points_a", "points_b"]].ffill().fillna(0)
    by_minute = score.groupby(g["minute"]).max().reindex(range(1, 40)).ffill().fillna(0)
    return pd.DataFrame({"minute": by_minute.index,
                         "margin": (by_minute["points_a"] - by_minute["points_b"]).to_numpy()})


def build():
    possessions, states = [], []
    for key in COMPETITIONS:
        raw = pd.read_csv(RAW / f"{key}_play_by_play.csv", usecols=COLUMNS, low_memory=False)
        for col in ["game_id", "team_id", "play_type"]:
            raw[col] = raw[col].astype(str).str.strip().astype("category")
        raw = raw.sort_values(["game_id", "number_of_play"])
        for game, g in raw.groupby("game_id", observed=True):
            rows = game_possessions(list(zip(g["team_id"], g["play_type"], g["minute"],
                                             strict=True)))
            possessions += [{"game_id": game, **r} for r in rows]
            states.append(minute_states(g).assign(game_id=game))
        del raw
    PROCESSED.mkdir(parents=True, exist_ok=True)
    p = pd.DataFrame(possessions).drop(columns="last_made")
    p.to_pickle(PROCESSED / "possessions.pkl")
    pd.concat(states, ignore_index=True).to_pickle(PROCESSED / "states.pkl")


def main():
    from .common import save

    build()
    p = pd.read_pickle(PROCESSED / "possessions.pkl")
    games = p["game_id"].nunique()
    p = p[p["points"] <= 6]
    summary = p.groupby("start").agg(possessions=("points", "size"),
                                     points_per_possession=("points", "mean"),
                                     turnover_rate=("turnover", "mean"),
                                     three_rate=("three", "mean")).reset_index()
    save(summary, "possession_start.csv")
    save(pd.DataFrame({"games": [games], "possessions": [len(p)],
                       "per_team_game": [len(p) / games / 2]}), "possession_summary.csv")
