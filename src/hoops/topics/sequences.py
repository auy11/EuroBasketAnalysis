"""Apriori rules on possessions: which circumstances go with scoring?"""

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

from ..config import PROCESSED
from .common import save


def transactions(p: pd.DataFrame) -> pd.DataFrame:
    items = {f"start: {s}": p["start"] == s
             for s in ["defensive rebound", "opponent score", "steal"]}
    items["first quarter"] = p["minute"] <= 10
    items["last five minutes"] = p["minute"] >= 36
    items["offensive rebound"] = p["off_rebound"]
    items["three attempted"] = p["three"]
    # Free throws are left out: going to the line is nearly the same event as scoring.
    items["SCORE"] = p["points"] > 0
    items["NO SCORE"] = p["points"] == 0
    return pd.DataFrame(items)


def main():
    d = transactions(pd.read_pickle(PROCESSED / "possessions.pkl"))
    sets = apriori(d, min_support=0.01, use_colnames=True, max_len=4, low_memory=True)
    rules = association_rules(sets, metric="confidence", min_threshold=0.45)
    rules = rules[rules["consequents"].isin([frozenset({"SCORE"}), frozenset({"NO SCORE"})])]
    rules = rules.assign(
        antecedent=rules["antecedents"].map(lambda s: " + ".join(sorted(s))),
        consequent=rules["consequents"].map(lambda s: next(iter(s))))
    cols = ["antecedent", "consequent", "support", "confidence", "lift"]
    save(rules.sort_values("lift", ascending=False)[cols].head(12), "sequence_rules.csv")
