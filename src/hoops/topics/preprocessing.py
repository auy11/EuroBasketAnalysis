"""Player-season table: cleaning, missing values, outliers, discretisation, scaling, PCA."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ..config import SEED
from .common import figure, load, save

COUNTS = ["points", "two_points_attempted", "three_points_attempted", "free_throws_attempted",
          "offensive_rebounds", "defensive_rebounds", "assists", "steals", "turnovers",
          "blocks_favour", "fouls_committed", "fouls_received"]
SHOOTING = ["two_points_percentage", "three_points_percentage", "free_throws_percentage"]
FEATURES = [f"{c}_36" for c in COUNTS] + SHOOTING


def player_table(min_games: int = 10, min_minutes: float = 10) -> pd.DataFrame:
    """Per-36-minute statistics of players with enough playing time."""
    raw = load("players")
    keep = (raw["games_played"] >= min_games) & (raw["minutes_per_game"] >= min_minutes)
    d = raw[keep].copy()
    for c in COUNTS:
        d[f"{c}_36"] = d[c] / d["minutes"] * 36
    # A percentage without attempts is unknown, not zero.
    for c in SHOOTING:
        attempts = c.replace("percentage", "attempted")
        d.loc[d[attempts] == 0, c] = np.nan
    return d.reset_index(drop=True)


def impute(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(**{c: d[c].fillna(d[c].median()) for c in FEATURES})


def main():
    d = player_table()
    missing = d[FEATURES].isna().sum()
    save(missing[missing > 0].rename("missing").reset_index(), "prep_missing.csv")
    d = impute(d)

    q1, q3 = d[FEATURES].quantile(0.25), d[FEATURES].quantile(0.75)
    iqr = ((d[FEATURES] < q1 - 1.5 * (q3 - q1)) | (d[FEATURES] > q3 + 1.5 * (q3 - q1))).any(axis=1)
    forest = IsolationForest(contamination=0.02, random_state=SEED).fit_predict(d[FEATURES]) == -1
    save(pd.DataFrame({"rows": [len(d)], "iqr_outliers": [iqr.sum()],
                       "isolation_forest_outliers": [forest.sum()]}), "prep_outliers.csv")

    bands = pd.qcut(d["valuation_per_game"], 4, labels=["low", "mid", "high", "elite"])
    save(bands.value_counts(sort=False).rename("players").reset_index(), "prep_bands.csv")

    plt.figure(figsize=(9, 8))
    plt.imshow(d[FEATURES].corr(), cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=8)
    plt.yticks(range(len(FEATURES)), FEATURES, fontsize=8)
    plt.colorbar(shrink=0.7)
    figure("correlation.png")

    pca = PCA().fit(StandardScaler().fit_transform(d[FEATURES]))
    plt.figure(figsize=(6, 3.5))
    plt.plot(range(1, len(FEATURES) + 1), np.cumsum(pca.explained_variance_ratio_), "o-")
    plt.xlabel("Principal components")
    plt.ylabel("Cumulative explained variance")
    figure("pca.png")
