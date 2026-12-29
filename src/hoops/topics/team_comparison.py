"""Named clubs side by side: ratings, four factors, Elo history and head-to-head records."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import figure, load, save
from .elo import game_table
from .team_seasons import factors

SEASON = 2025  # last complete season
COUNTS = ["two_points_made", "two_points_attempted", "three_points_made",
          "three_points_attempted", "free_throws_attempted", "offensive_rebounds",
          "defensive_rebounds", "assists", "turnovers", "steals"]


def games_with_opponent() -> pd.DataFrame:
    """One row per team and game, with the opponent's counts attached."""
    from .classification import team_games

    t = team_games()
    opp = t[["game_id", "home", "team_id"] + COUNTS].assign(home=lambda d: 1 - d["home"])
    opp = opp.rename(columns={c: f"opp_{c}" for c in ["team_id"] + COUNTS})
    return t.merge(opp, on=["game_id", "home"])


def names(head: pd.DataFrame) -> dict:
    """Latest name of every club code (sponsors change the names over time)."""
    long = pd.concat([
        head[["date", "team_id_a", "team_a"]].set_axis(["date", "id", "name"], axis=1),
        head[["date", "team_id_b", "team_b"]].set_axis(["date", "id", "name"], axis=1),
    ]).sort_values("date")
    return long.groupby("id")["name"].last().str.title().to_dict()


def profile(t: pd.DataFrame) -> pd.DataFrame:
    """Totals per team: win rate, ratings per 100 possessions and four factors."""
    cols = COUNTS + [f"opp_{c}" for c in COUNTS] + ["points", "points_allowed", "win"]
    g = t.groupby("team_id")
    s = g[cols].sum()
    own = factors(s)
    swapped = s.rename(columns={**{c: f"opp_{c}" for c in COUNTS},
                                **{f"opp_{c}": c for c in COUNTS}})
    other = factors(swapped)
    poss = (own["pace"] + other["pace"]) / 2
    out = pd.DataFrame({
        "games": g.size(),
        "win_rate": s["win"] / g.size(),
        "off_rating": 100 * s["points"] / poss,
        "def_rating": 100 * s["points_allowed"] / poss,
    })
    out["net_rating"] = out["off_rating"] - out["def_rating"]
    for c in ["efg", "tov_rate", "oreb_rate", "ft_rate"]:
        out[c] = own[c]
        out[f"opp_{c}"] = other[c]
    return out


def main():
    t = games_with_opponent()
    head = load("header")
    for c in ["team_id_a", "team_id_b"]:
        head[c] = head[c].astype(str).str.strip()
    label = names(head)

    for competition, short in [("EuroLeague", "euroleague"), ("EuroCup", "eurocup")]:
        sub = t[(t["competition"] == competition) & (t["season"] == SEASON)]
        p = profile(sub).sort_values(["win_rate", "net_rating"], ascending=False)
        p.insert(0, "team", [label[i] for i in p.index])
        save(p.reset_index(), f"teams_{short}.csv")

    league = profile(t[(t["competition"] == "EuroLeague") & (t["season"] == SEASON)])
    top = league.sort_values(["win_rate", "net_rating"], ascending=False).head(8).index.tolist()

    plt.figure(figsize=(7, 6))
    plt.scatter(league["off_rating"], league["def_rating"], color="#31688e")
    for i, r in league.iterrows():
        plt.annotate(i, (r["off_rating"], r["def_rating"]), fontsize=8,
                     xytext=(3, 3), textcoords="offset points")
    plt.axvline(league["off_rating"].mean(), color="grey", ls="--", lw=0.8)
    plt.axhline(league["def_rating"].mean(), color="grey", ls="--", lw=0.8)
    plt.gca().invert_yaxis()
    plt.xlabel("Offensive rating (higher is better)")
    plt.ylabel("Defensive rating (lower is better, axis inverted)")
    figure("team_ratings.png")

    # z-scores within the season, signed so that positive is always good.
    measures = {"efg": 1, "opp_efg": -1, "tov_rate": -1, "opp_tov_rate": 1,
                "oreb_rate": 1, "opp_oreb_rate": -1, "ft_rate": 1, "opp_ft_rate": -1}
    z = pd.DataFrame({m: s * (league[m] - league[m].mean()) / league[m].std()
                      for m, s in measures.items()}).loc[top]
    plt.figure(figsize=(8, 4.5))
    plt.imshow(z, cmap="RdYlGn", vmin=-2, vmax=2, aspect="auto")
    plt.xticks(range(len(measures)), ["eFG", "Opp. eFG", "TOV", "Opp. TOV", "OReb",
                                      "Opp. OReb", "FT", "Opp. FT"], fontsize=8)
    plt.yticks(range(len(top)), [label[i] for i in top], fontsize=7)
    for (i, j), v in np.ndenumerate(z.to_numpy()):
        plt.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7)
    figure("team_factors.png")

    # Head-to-head since 2016-17 among the same eight clubs.
    h = t[(t["season"] >= 2016) & t["team_id"].isin(top) & t["opp_team_id"].isin(top)]
    wins = h.pivot_table(index="team_id", columns="opp_team_id", values="win", aggfunc="sum")
    played = h.pivot_table(index="team_id", columns="opp_team_id", values="win", aggfunc="size")
    wins, played = wins.reindex(index=top, columns=top), played.reindex(index=top, columns=top)
    cell = [["-" if i == j or np.isnan(played.loc[i, j]) else
             f"{int(wins.loc[i, j])}-{int(played.loc[i, j] - wins.loc[i, j])}" for j in top]
            for i in top]
    save(pd.DataFrame(cell, index=top, columns=top).rename_axis("team").reset_index(),
         "head_to_head.csv")
    total = pd.DataFrame({"team": [label[i] for i in top], "code": top,
                          "games": played.sum(axis=1).astype(int).to_numpy(),
                          "win_rate": (wins.sum(axis=1) / played.sum(axis=1)).to_numpy()})
    save(total.sort_values("win_rate", ascending=False), "head_to_head_total.csv")

    g = game_table()
    g = g[g["competition"] == "EuroLeague"]
    long = pd.concat([
        g[["date", "season", "team_id_a", "elo_home"]].set_axis(
            ["date", "season", "team", "elo"], axis=1),
        g[["date", "season", "team_id_b", "elo_away"]].set_axis(
            ["date", "season", "team", "elo"], axis=1)])
    mean = long.groupby(["team", "season"])["elo"].mean().unstack("team")
    plt.figure(figsize=(10, 4.5))
    for i in top[:6]:
        if i in mean:
            plt.plot(mean.index, mean[i], marker="o", ms=3, label=label[i])
    plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    plt.ylabel("Mean Elo rating")
    plt.xlabel("Season (start year)")
    plt.legend(fontsize=7, ncol=2)
    figure("team_elo.png")
