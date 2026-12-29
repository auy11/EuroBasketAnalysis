"""Who wins? Pre-game prediction with single models and ensembles."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..config import SEED, TEST_FROM, VALID_SEASON
from .common import figure, load, save

STATS = ["points", "points_allowed", "total_rebounds", "assists", "turnovers", "steals",
         "valuation", "three_rate", "win"]


def team_games() -> pd.DataFrame:
    """One row per team and game, from the team-total rows of the box scores."""
    box = load("box_score")
    teams = box[box["player_id"] == box["team_id"]].copy()
    head = load("header")[["game_id", "date", "team_id_a", "score_a", "score_b"]]
    t = teams.merge(head, on="game_id")
    t["home"] = (t["team_id"] == t["team_id_a"]).astype(int)
    t["points_allowed"] = np.where(t["home"] == 1, t["score_b"], t["score_a"])
    t["win"] = (t["points"] > t["points_allowed"]).astype(int)
    t["three_rate"] = t["three_points_made"] / t["three_points_attempted"].clip(lower=1)
    return t


def form(t: pd.DataFrame, min_games: int = 5) -> pd.DataFrame:
    """Each team's averages over its earlier games of the season (never the current one)."""
    t = t.sort_values(["date", "game_id"]).reset_index(drop=True)
    grouped = t.groupby(["competition", "season", "team_id"])
    for c in STATS:
        t[f"form_{c}"] = grouped[c].transform(lambda s: s.shift().expanding(min_games).mean())
    return t


def matchups() -> tuple[pd.DataFrame, list[str]]:
    """Home-minus-away form differences; the target is a home win."""
    t = form(team_games())
    cols = [f"form_{c}" for c in STATS]
    home = t[t["home"] == 1].set_index("game_id")
    away = t[t["home"] == 0].set_index("game_id")
    d = (home[cols] - away[cols]).dropna()
    meta = home.loc[d.index, ["season", "win"]]
    return d.join(meta), cols


def models() -> dict:
    """Name -> candidate settings; one is picked on the validation season."""
    def scaled(m):
        return make_pipeline(StandardScaler(), m)

    logit = [scaled(LogisticRegression(C=c)) for c in (0.01, 0.1, 1)]
    return {
        "Logistic regression": logit,
        "Naive Bayes": [GaussianNB()],
        "Decision tree": [DecisionTreeClassifier(max_depth=d, random_state=SEED)
                          for d in (2, 3, 5)],
        "k-NN": [scaled(KNeighborsClassifier(k)) for k in (15, 35, 75)],
        "SVM (RBF)": [scaled(SVC(C=c, probability=True, random_state=SEED))
                      for c in (0.1, 1)],
        "Random forest": [RandomForestClassifier(300, min_samples_leaf=n, random_state=SEED)
                          for n in (5, 20, 50)],
        "AdaBoost": [AdaBoostClassifier(n_estimators=n, random_state=SEED) for n in (50, 150)],
        "Gradient boosting": [GradientBoostingClassifier(n_estimators=n, max_depth=2,
                                                         random_state=SEED) for n in (50, 150)],
        "Voting ensemble": [VotingClassifier(
            [("lr", scaled(LogisticRegression(C=0.1))),
             ("rf", RandomForestClassifier(300, min_samples_leaf=20, random_state=SEED)),
             ("nb", GaussianNB())], voting="soft")],
    }


def metrics(y, pred, proba) -> dict:
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "auc": roc_auc_score(y, proba)}


def main():
    d, cols = matchups()
    train, valid = d["season"] < VALID_SEASON, d["season"] == VALID_SEASON
    test = d["season"] >= TEST_FROM
    X, y = d[cols], d["win"]
    print("games train/valid/test:", train.sum(), valid.sum(), test.sum())

    ones = np.ones(test.sum(), dtype=int)
    rows = [{"model": "Baseline: home team wins", "valid_f1": f1_score(y[valid], [1] * valid.sum()),
             **metrics(y[test], ones, ones * y[train].mean())}]
    fitted = {}
    for name, settings in models().items():
        scores = [np.mean(m.fit(X[train], y[train]).predict(X[valid]) == y[valid])
                  for m in settings]
        model = settings[int(np.argmax(scores))]
        valid_f1 = f1_score(y[valid], model.fit(X[train], y[train]).predict(X[valid]))
        model.fit(X[~test], y[~test])
        proba = model.predict_proba(X[test])[:, 1]
        rows.append({"model": name, "valid_accuracy": max(scores), "valid_f1": valid_f1,
                     **metrics(y[test], model.predict(X[test]), proba)})
        fitted[name] = model
    table = pd.DataFrame(rows)
    save(table, "classification_results.csv")

    best = table.loc[table["valid_accuracy"].idxmax(), "model"]
    print("chosen on validation:", best)
    ConfusionMatrixDisplay.from_predictions(
        y[test], fitted[best].predict(X[test]), display_labels=["Away win", "Home win"],
        cmap="Blues", colorbar=False)
    plt.title(best)
    figure("confusion_matrix.png")

    imp = permutation_importance(fitted[best], X[test], y[test], n_repeats=10, random_state=SEED)
    save(pd.DataFrame({"feature": cols, "importance": imp.importances_mean})
         .sort_values("importance", ascending=False), "classification_importance.csv")
