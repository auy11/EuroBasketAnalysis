"""Pre-game winner: feature sets, tuned models, stacking, significance and SHAP."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import binomtest
from sklearn.ensemble import (
    BaggingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..config import SEED, TEST_FROM
from .classification import matchups
from .common import figure, save
from .elo import game_table


def data():
    d, form_cols = matchups()
    g = game_table().set_index("game_id")
    d = d.join((g["elo_home"] - g["elo_away"]).rename("elo_diff")).join(g["date"])
    return d.sort_values("date"), form_cols


def searches() -> dict:
    cv = TimeSeriesSplit(5)

    def search(model, grid):
        return GridSearchCV(model, grid, cv=cv, scoring="neg_log_loss")

    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return {
        "Logistic regression": search(logit, {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        "Bagged trees": search(
            BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=20), random_state=SEED),
            {"n_estimators": [100, 200]}),
        "Random forest": search(RandomForestClassifier(300, random_state=SEED),
                                {"min_samples_leaf": [10, 30, 60], "max_features": [2, "sqrt"]}),
        "Gradient boosting": search(HistGradientBoostingClassifier(random_state=SEED),
                                    {"learning_rate": [0.01, 0.03], "max_iter": [100, 200],
                                     "max_leaf_nodes": [7, 15]}),
        "Neural network": search(
            make_pipeline(StandardScaler(), MLPClassifier(max_iter=600, random_state=SEED)),
            {"mlpclassifier__hidden_layer_sizes": [(8,), (16, 8)],
             "mlpclassifier__alpha": [0.1, 1.0]}),
        "Stacking": StackingClassifier(
            [("lr", make_pipeline(StandardScaler(), LogisticRegression(C=0.1))),
             ("rf", RandomForestClassifier(300, min_samples_leaf=30, random_state=SEED)),
             ("gb", HistGradientBoostingClassifier(learning_rate=0.02, max_iter=100,
                                                   random_state=SEED))],
            final_estimator=LogisticRegression()),
    }


def main():
    d, form_cols = data()
    train, test = d["season"] < TEST_FROM, d["season"] >= TEST_FROM
    y = d["win"]
    sets = {"Form": form_cols, "Elo": ["elo_diff"], "Form + Elo": form_cols + ["elo_diff"]}
    rows = []
    for name, cols in sets.items():
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1))
        p = m.fit(d.loc[train, cols], y[train]).predict_proba(d.loc[test, cols])[:, 1]
        rows.append({"features": name, "accuracy": accuracy_score(y[test], p > 0.5),
                     "log_loss": log_loss(y[test], p), "auc": roc_auc_score(y[test], p)})
    save(pd.DataFrame(rows), "feature_sets.csv")

    cols = sets["Form + Elo"]
    rows, probs, fitted, params = [], {}, {}, []
    for name, m in searches().items():
        m.fit(d.loc[train, cols], y[train])
        p = probs[name] = m.predict_proba(d.loc[test, cols])[:, 1]
        fitted[name] = m
        if hasattr(m, "best_params_"):
            params.append({"model": name, "best_parameters": ", ".join(
                f"{k.split('__')[-1]}={v}" for k, v in m.best_params_.items())})
        rows.append({"model": name, "accuracy": accuracy_score(y[test], p > 0.5),
                     "f1": f1_score(y[test], p > 0.5), "log_loss": log_loss(y[test], p),
                     "auc": roc_auc_score(y[test], p)})
    # McNemar's exact test against logistic regression.
    reference = (probs["Logistic regression"] > 0.5) == y[test]
    for r in rows:
        other = (probs[r["model"]] > 0.5) == y[test]
        a, b = int((reference & ~other).sum()), int((~reference & other).sum())
        r["mcnemar_p"] = binomtest(a, a + b, 0.5).pvalue if a + b else 1.0
    save(pd.DataFrame(rows), "tuned_results.csv")
    save(pd.DataFrame(params), "tuned_parameters.csv")

    plt.figure(figsize=(5, 5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y[test], p)
        plt.plot(fpr, tpr, label=name, lw=1)
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend(fontsize=8)
    figure("roc.png")

    booster = fitted["Gradient boosting"].best_estimator_
    values = shap.TreeExplainer(booster).shap_values(d.loc[test, cols])
    save(pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(values).mean(axis=0)})
         .sort_values("mean_abs_shap", ascending=False), "shap_importance.csv")
    shap.summary_plot(values, d.loc[test, cols], show=False, plot_size=(8, 4.5))
    figure("shap.png")
