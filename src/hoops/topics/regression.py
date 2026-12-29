"""Predict a player's valuation per game in the following season."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..config import SEED, TEST_FROM
from .common import save
from .preprocessing import FEATURES, impute, player_table

INPUTS = FEATURES + ["valuation_per_game", "minutes_per_game", "games_played"]
KEYS = ["player_id", "competition", "season"]


def pairs(d: pd.DataFrame) -> pd.DataFrame:
    """Join each season with the same player's next season in the same competition."""
    d = d.groupby(KEYS, as_index=False)[INPUTS].mean()  # players with two clubs
    nxt = d[KEYS + ["valuation_per_game"]].rename(columns={"valuation_per_game": "target"})
    return d.merge(nxt.assign(season=nxt["season"] - 1), on=KEYS)


def main():
    d = pairs(impute(player_table()))
    # season is the input season, so its target lies one year later.
    train, test = d["season"] < TEST_FROM - 1, d["season"] >= TEST_FROM - 1
    X, y = d[INPUTS], d["target"]
    preds = {"Baseline: same as this season": X.loc[test, "valuation_per_game"]}
    for name, model in {
        "Linear regression": LinearRegression(),
        "Ridge": RidgeCV(alphas=np.logspace(-2, 3, 20)),
        "Random forest": RandomForestRegressor(300, min_samples_leaf=10, random_state=SEED),
        "Gradient boosting": HistGradientBoostingRegressor(
            learning_rate=0.03, max_iter=200, random_state=SEED),
    }.items():
        preds[name] = model.fit(X[train], y[train]).predict(X[test])
    save(pd.DataFrame([
        {"model": n, "MAE": mean_absolute_error(y[test], p),
         "RMSE": mean_squared_error(y[test], p) ** 0.5, "R2": r2_score(y[test], p),
         "train_pairs": train.sum(), "test_pairs": test.sum()}
        for n, p in preds.items()]), "regression_results.csv")
