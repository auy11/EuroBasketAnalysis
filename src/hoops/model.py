"""Shot-make models, evaluation on later seasons, and out-of-fold expected points."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from .config import SEED, TEST_FROM, VALID_SEASON

FEATURES = ["distance", "angle", "value", "minute", "is_eurocup"]


def features(shots: pd.DataFrame) -> pd.DataFrame:
    return shots.assign(is_eurocup=(shots["competition"] == "EuroCup").astype(int))[FEATURES]


class TwoVersusThree(ClassifierMixin, BaseEstimator):
    """Baseline: the training make rate of two-pointers and of three-pointers."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.rates_ = pd.Series(np.asarray(y)).groupby(X["value"].to_numpy()).mean()
        return self

    def predict_proba(self, X):
        p = X["value"].map(self.rates_).to_numpy()
        return np.column_stack([1 - p, p])


def candidates() -> dict:
    splines = ColumnTransformer(
        [("geometry", SplineTransformer(n_knots=10), ["distance", "angle"])],
        remainder="passthrough",
    )
    return {
        "Baseline (2P/3P average)": TwoVersusThree(),
        "Logistic regression with splines": make_pipeline(
            splines, LogisticRegression(max_iter=2000)
        ),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
            min_samples_leaf=500, random_state=SEED,
        ),
    }


def score(y, p) -> dict:
    return {
        "log_loss": log_loss(y, p),
        "brier": brier_score_loss(y, p),
        "auc": roc_auc_score(y, p),
    }


def evaluate(shots: pd.DataFrame):
    """Pick a model on the validation season, then score every model on later seasons.

    Returns the metrics table, the chosen model name and its test predictions.
    """
    season = shots["season"]
    train, valid = season < VALID_SEASON, season == VALID_SEASON
    test = season >= TEST_FROM
    X, y = features(shots), shots["made"]
    rows, preds = [], {}
    for name, model in candidates().items():
        model.fit(X[train], y[train])
        val = score(y[valid], model.predict_proba(X[valid])[:, 1])
        model.fit(X[~test], y[~test])
        preds[name] = model.predict_proba(X[test])[:, 1]
        rows.append({"model": name, "valid_log_loss": val["log_loss"],
                     **score(y[test], preds[name])})
    table = pd.DataFrame(rows)
    best = table.loc[table["valid_log_loss"].idxmin(), "model"]
    return table, best, preds[best]


def out_of_fold(shots: pd.DataFrame, name: str) -> np.ndarray:
    """Make probability for every shot, from a model that never saw that shot's season."""
    X, y = features(shots), shots["made"]
    p = np.zeros(len(shots))
    for train, held in GroupKFold(n_splits=5).split(X, y, groups=shots["season"]):
        model = candidates()[name].fit(X.iloc[train], y.iloc[train])
        p[held] = model.predict_proba(X.iloc[held])[:, 1]
    return p
