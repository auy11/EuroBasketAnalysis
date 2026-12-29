"""Team level: what explains winning, team styles, and who reaches the playoffs."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import SEED
from .classification import team_games
from .common import figure, load, save

FACTORS = ["efg", "tov_rate", "oreb_rate", "ft_rate"]
EDGE = [f"{c}_edge" for c in FACTORS]
STYLE = ["three_share", "ft_rate", "assist_rate", "oreb_rate", "tov_rate", "pace", "steal_rate"]
KEYS = ["competition", "season", "team_id"]
GROUP_PHASES = {"REGULAR SEASON", "TOP 16", "TOP SIXTEEN", "LAST 16", "LAST 32"}


def factors(t: pd.DataFrame) -> pd.DataFrame:
    """Dean Oliver's four factors plus style measures, from summed box-score counts."""
    fga = t["two_points_attempted"] + t["three_points_attempted"]
    fgm = t["two_points_made"] + t["three_points_made"]
    poss = fga + 0.44 * t["free_throws_attempted"] + t["turnovers"] - t["offensive_rebounds"]
    return pd.DataFrame({
        "efg": (fgm + 0.5 * t["three_points_made"]) / fga,
        "tov_rate": t["turnovers"] / (poss + t["offensive_rebounds"]),
        "oreb_rate": t["offensive_rebounds"]
        / (t["offensive_rebounds"] + t["opp_defensive_rebounds"]),
        "ft_rate": t["free_throws_attempted"] / fga,
        "three_share": t["three_points_attempted"] / fga,
        "assist_rate": t["assists"] / fgm,
        "steal_rate": t["steals"] / poss,
        "pace": poss,
    }, index=t.index)


def season_table() -> pd.DataFrame:
    t = team_games()
    counts = ["two_points_made", "two_points_attempted", "three_points_made",
              "three_points_attempted", "free_throws_attempted", "offensive_rebounds",
              "defensive_rebounds", "assists", "turnovers", "steals"]
    opp = t[["game_id", "home"] + counts].assign(home=lambda d: 1 - d["home"])
    opp = opp.rename(columns={c: f"opp_{c}" for c in counts})
    t = t.merge(opp, on=["game_id", "home"])
    own = factors(t)
    swapped = t.rename(columns={**{c: f"opp_{c}" for c in counts},
                                **{f"opp_{c}": c for c in counts}})
    other = factors(swapped)
    t = pd.concat([t, own], axis=1)
    for c in FACTORS:
        t[f"{c}_edge"] = own[c] - other[c]
    g = t.groupby(KEYS)
    out = g[["win"] + EDGE + STYLE].mean()
    out["games"] = g.size()
    return out[out["games"] >= 8].reset_index()


def playoff_table(first: int = 10) -> pd.DataFrame:
    """Features from each team's first regular-season games; did it reach the playoffs later?"""
    t = team_games()
    t = t.drop(columns="phase", errors="ignore")
    t = t.merge(load("header")[["game_id", "phase"]], on="game_id").sort_values(["date", "game_id"])
    t["diff"] = t["points"] - t["points_allowed"]
    reached = set(t.loc[~t["phase"].str.upper().str.strip().isin(GROUP_PHASES), KEYS]
                  .itertuples(index=False, name=None))
    finished = {(c, s) for c, s, _ in reached}
    early = t[t["phase"].str.upper().str.strip() == "REGULAR SEASON"].groupby(KEYS).head(first)
    g = early.groupby(KEYS)
    x = g[["win", "diff", "total_rebounds", "assists", "turnovers", "valuation"]].mean()
    x = x[g.size() == first].reset_index()
    keys = list(x[KEYS].itertuples(index=False, name=None))
    x["playoffs"] = [int(k in reached) for k in keys]
    return x[[(k[0], k[1]) in finished and k[1] < t["season"].max() for k in keys]]


def main():
    s = season_table()
    X = StandardScaler().fit_transform(s[EDGE])
    lr = LinearRegression().fit(X, s["win"])
    save(pd.DataFrame({"factor_edge": FACTORS, "win_rate_per_sd": lr.coef_,
                       "r2": lr.score(X, s["win"]), "team_seasons": len(s)}),
         "four_factors.csv")

    Z = StandardScaler().fit_transform(s[STYLE])
    labels = KMeans(4, n_init=20, random_state=SEED).fit_predict(Z)
    profile = s.groupby(labels)[STYLE + ["win"]].mean()
    profile.insert(0, "teams", s.groupby(labels).size())
    save(profile.reset_index(names="style"), "team_styles.csv")
    xy = PCA(2).fit_transform(Z)
    plt.figure(figsize=(6, 4.5))
    for k in range(4):
        plt.scatter(*xy[labels == k].T, s=14, alpha=0.6, label=f"Style {k}")
    plt.legend()
    plt.xlabel("First principal component")
    plt.ylabel("Second principal component")
    figure("team_styles.png")

    d = playoff_table()
    cols = ["win", "diff", "total_rebounds", "assists", "turnovers", "valuation"]
    train, test = d["season"] < 2023, d["season"] >= 2023
    y = d["playoffs"]
    rows = []
    for name, model in {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Random forest": RandomForestClassifier(300, min_samples_leaf=10, random_state=SEED),
    }.items():
        cv = cross_val_predict(model, d.loc[train, cols], y[train], cv=5)
        model.fit(d.loc[train, cols], y[train])
        p = model.predict_proba(d.loc[test, cols])[:, 1]
        rows.append({"model": name, "cv_accuracy": accuracy_score(y[train], cv),
                     "accuracy": accuracy_score(y[test], p > 0.5),
                     "f1": f1_score(y[test], p > 0.5), "auc": roc_auc_score(y[test], p),
                     "majority_accuracy": max(y[test].mean(), 1 - y[test].mean()),
                     "train_n": int(train.sum()), "test_n": int(np.sum(test))})
    save(pd.DataFrame(rows), "playoff_results.csv")
