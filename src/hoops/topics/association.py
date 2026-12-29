"""Apriori rules linking a team's edge in a game to winning it.

The items describe the same game as the result, so the rules describe and do not predict.
"""

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

from .classification import team_games
from .common import save

EDGES = {"total_rebounds": "more rebounds", "assists": "more assists",
         "steals": "more steals", "three_rate": "better 3P%"}


def transactions() -> pd.DataFrame:
    t = team_games()
    cols = list(EDGES) + ["turnovers"]
    opponent = t[["game_id", "home"] + cols].assign(home=lambda d: 1 - d["home"])
    t = t.merge(opponent, on=["game_id", "home"], suffixes=("", "_opp"))
    items = {name: t[c] > t[f"{c}_opp"] for c, name in EDGES.items()}
    items["fewer turnovers"] = t["turnovers"] < t["turnovers_opp"]
    items["home"] = t["home"] == 1
    items["WIN"] = t["win"] == 1
    items["LOSS"] = t["win"] == 0
    return pd.DataFrame(items)


def main():
    d = transactions()
    sets = apriori(d, min_support=0.05, use_colnames=True, max_len=5)
    rules = association_rules(sets, metric="confidence", min_threshold=0.6)
    rules = rules[rules["consequents"].isin([frozenset({"WIN"}), frozenset({"LOSS"})])]
    rules = rules.assign(
        antecedent=rules["antecedents"].map(lambda s: " + ".join(sorted(s))),
        consequent=rules["consequents"].map(lambda s: next(iter(s))),
    )
    cols = ["antecedent", "consequent", "support", "confidence", "lift"]
    save(rules.sort_values(["lift", "support"], ascending=False)[cols], "association_all.csv")
    single = rules[rules["antecedents"].map(len) == 1]
    save(single.sort_values("lift", ascending=False)[cols], "association_single.csv")
    print("itemsets:", len(sets), "rules:", len(rules))
