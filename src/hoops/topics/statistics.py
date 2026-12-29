"""Hypothesis tests on home advantage, the two competitions and long-run trends."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ..config import SEED
from .classification import team_games
from .common import figure, save


def interval(x: np.ndarray, n: int = 2000) -> tuple[float, float]:
    """Bootstrap 95% interval of the mean."""
    rng = np.random.default_rng(SEED)
    means = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return tuple(np.percentile(means, [2.5, 97.5]))


def main():
    t = team_games()
    home = t[t["home"] == 1]
    margin = home["points"] - home["points_allowed"]
    covid = home["season"] == 2020
    normal = home["season"].isin([2017, 2018, 2022, 2023])
    rows = []

    def add(question, test, statistic, p, effect):
        rows.append({"question": question, "test": test, "statistic": statistic,
                     "p_value": f"{p:.2g}", "effect": effect})

    wins = int(home["win"].sum())
    b = stats.binomtest(wins, len(home), 0.5)
    add("Do home teams win more than half?", "Binomial", wins / len(home), b.pvalue,
        f"{wins / len(home):.3f} home win rate")
    table = [[home[covid]["win"].sum(), (1 - home[covid]["win"]).sum()],
             [home[normal]["win"].sum(), (1 - home[normal]["win"]).sum()]]
    chi = stats.chi2_contingency(table)
    add("Was home advantage lower in 2020-21?", "Chi-square", chi.statistic, chi.pvalue,
        f"{home[covid]['win'].mean():.3f} v {home[normal]['win'].mean():.3f}")
    for col, label in [("points", "points"), ("three_rate", "three-point percentage"),
                       ("turnovers", "turnovers")]:
        a = t[t["competition"] == "EuroLeague"][col].dropna()
        c = t[t["competition"] == "EuroCup"][col].dropna()
        w = stats.ttest_ind(a, c, equal_var=False)
        d = (a.mean() - c.mean()) / np.sqrt((a.var() + c.var()) / 2)
        add(f"Do the competitions differ in {label}?", "Welch t", w.statistic, w.pvalue,
            f"Cohen d = {d:+.3f}")
    season = t[t["season"] < t["season"].max()].groupby("season")["points"].mean()
    rho = stats.spearmanr(season.index, season.values)
    add("Has scoring risen over the seasons?", "Spearman", rho.statistic, rho.pvalue,
        f"rho = {rho.statistic:.2f}")
    low, high = interval(margin.to_numpy())
    add("How large is the home margin?", "Bootstrap", margin.mean(), 0.0005,
        f"95% interval {low:.2f} to {high:.2f} points")
    rows[-1]["p_value"] = "-"
    save(pd.DataFrame(rows), "hypothesis_tests.csv")

    by = home[home["season"] < home["season"].max()].groupby("season")["win"].mean()
    plt.figure(figsize=(8, 3.5))
    plt.plot(by.index, by.values, "o-")
    plt.axhline(0.5, color="grey", ls="--")
    plt.ylabel("Home win rate")
    plt.xlabel("Season (start year)")
    plt.xticks(range(int(by.index.min()), int(by.index.max()) + 1, 3))
    figure("home_advantage.png")

    _, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, col in zip(axes, ["points", "turnovers", "total_rebounds"], strict=True):
        ax.hist(t[col].dropna(), bins=30, color="#31688e")
        ax.set_title(col.replace("_", " "))
    figure("distributions.png")
