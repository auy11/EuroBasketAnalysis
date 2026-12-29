"""In-game win probability from the margin, the clock and pre-game Elo."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import PROCESSED, SEED, TEST_FROM, VALID_SEASON
from .common import figure, save
from .elo import game_table

LAGS = [1, 3, 5, 10]
BASE = ["margin", "left", "margin_time", "elo_diff"]
MOMENTUM = BASE + [f"swing_{k}" for k in LAGS]


def table() -> pd.DataFrame:
    s = pd.read_pickle(PROCESSED / "states.pkl")
    for k in LAGS:
        s[f"swing_{k}"] = s["margin"] - s.groupby("game_id")["margin"].shift(k, fill_value=0)
    g = game_table()
    g = g.assign(win=(g["score_a"] > g["score_b"]).astype(int),
                 elo_diff=g["elo_home"] - g["elo_away"])
    s = s.merge(g[["game_id", "season", "competition", "date", "team_a", "team_b", "win",
                   "elo_diff"]], on="game_id")
    s["left"] = 40 - s["minute"]
    s["margin_time"] = s["margin"] / np.sqrt(s["left"])
    return s


def main():
    d = table()
    train = d["season"] < VALID_SEASON
    valid = d["season"] == VALID_SEASON
    test = d["season"] >= TEST_FROM

    def logistic():
        return make_pipeline(StandardScaler(), LogisticRegression())

    def network():
        return make_pipeline(StandardScaler(), MLPClassifier(
            (32, 16), alpha=1e-3, batch_size=512, max_iter=60,
            early_stopping=True, n_iter_no_change=5,
            random_state=SEED))

    def boosting():
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200,
                                              min_samples_leaf=500, random_state=SEED)

    specs = {"Logistic (margin, time, Elo)": (logistic, BASE),
             "Logistic + momentum": (logistic, MOMENTUM),
             "Gradient boosting": (boosting, MOMENTUM),
             "Neural network": (network, MOMENTUM)}
    rows, models = [], {}
    for name, (make, cols) in specs.items():
        m = make().fit(d.loc[train, cols], d.loc[train, "win"])
        val = log_loss(d.loc[valid, "win"], m.predict_proba(d.loc[valid, cols])[:, 1])
        m.fit(d.loc[~test, cols], d.loc[~test, "win"])
        p = m.predict_proba(d.loc[test, cols])[:, 1]
        y = d.loc[test, "win"]
        rows.append({"model": name, "valid_log_loss": val, "log_loss": log_loss(y, p),
                     "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p),
                     "accuracy": ((p > 0.5) == y).mean()})
        models[name] = (m, cols, p)
    results = pd.DataFrame(rows)
    save(results, "wp_results.csv")
    best = results.loc[results["valid_log_loss"].idxmin(), "model"]
    model, cols, p = models[best]

    t = d[test].assign(p=p)
    stage = pd.cut(t["minute"], [0, 10, 20, 30, 35, 39],
                   labels=["1-10", "11-20", "21-30", "31-35", "36-39"])
    save(pd.DataFrame([{"minutes": k, "accuracy": ((g.p > 0.5) == g.win).mean(),
                        "brier": brier_score_loss(g.win, g.p)}
                       for k, g in t.groupby(stage, observed=True)]), "wp_by_stage.csv")

    d["p"] = model.predict_proba(d[cols])[:, 1]
    d[["game_id", "season", "competition", "date", "team_a", "team_b", "minute", "margin",
       "p", "win"]].to_pickle(PROCESSED / "win_probability.pkl")

    # The biggest comeback in the test seasons, by the lowest probability the winner had.
    t = d[test]
    winner_p = np.where(t["win"] == 1, t["p"], 1 - t["p"])
    game = t.iloc[int(np.argmin(winner_p))]["game_id"]
    g = d[d["game_id"] == game]
    plt.figure(figsize=(9, 3.5))
    plt.plot(g["minute"], g["p"], "o-", ms=3)
    plt.axhline(0.5, color="grey", ls="--")
    plt.ylim(0, 1)
    plt.title(f"{g['team_a'].iloc[0]} v {g['team_b'].iloc[0]} ({g['date'].iloc[0]})", fontsize=9)
    plt.xlabel("Minute")
    plt.ylabel("Home win probability")
    figure("win_probability.png")
