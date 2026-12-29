"""Player-season metrics built on expected points."""

import numpy as np
import pandas as pd

KEYS = ["competition", "season", "player_id"]


def player_seasons(shots: pd.DataFrame) -> pd.DataFrame:
    """One row per player, season and competition.

    xpps   : expected points per shot (quality of the shots taken)
    making : actual minus expected points per shot, relative to the league that season
    """
    s = shots.assign(
        pts=shots["made"] * shots["value"],
        xpts=shots["xp"] * shots["value"],
        var=shots["value"] ** 2 * shots["xp"] * (1 - shots["xp"]),
    )
    # Compare with the league's own level that season, so model drift does not count as skill.
    residual = s["pts"] - s["xpts"]
    s["resid"] = residual - residual.groupby([s["competition"], s["season"]]).transform("mean")
    out = s.groupby(KEYS).agg(
        player=("player", "first"), shots=("pts", "size"), pps=("pts", "mean"),
        xpps=("xpts", "mean"), making=("resid", "mean"), noise=("var", "mean"),
    ).reset_index()
    return out


def shrink(table: pd.DataFrame, min_shots: int = 50) -> pd.DataFrame:
    """Empirical-Bayes shrinkage of shot making toward zero for small samples."""
    base = table[table["shots"] >= min_shots]
    between = base["making"].var() - (base["noise"] / base["shots"]).mean()
    between = max(between, 1e-6)
    k = table["noise"] / between
    out = table.assign(making_adj=table["making"] * table["shots"] / (table["shots"] + k))
    return out.drop(columns="noise")


def year_to_year(table: pd.DataFrame, min_shots: int = 150) -> pd.DataFrame:
    """Correlation of each metric between consecutive seasons of the same player."""
    q = table[table["shots"] >= min_shots]
    nxt = q.assign(season=q["season"] - 1)
    pairs = q.merge(nxt, on=KEYS, suffixes=("", "_next"))
    return pd.DataFrame(
        [{"metric": m, "correlation": np.corrcoef(pairs[m], pairs[f"{m}_next"])[0, 1],
          "pairs": len(pairs)} for m in ["xpps", "making", "pps"]]
    )


def step_up(table: pd.DataFrame, min_shots: int = 100) -> pd.DataFrame:
    """Players with a EuroCup season followed by a EuroLeague season."""
    q = table[table["shots"] >= min_shots]
    cup = q[q["competition"] == "EuroCup"]
    league = q[q["competition"] == "EuroLeague"]
    league = league.assign(season=league["season"] - 1)
    return cup.merge(league, on=["season", "player_id"], suffixes=("_cup", "_league"))
