"""Write LaTeX tables from reports/tables/*.csv. Run from the repository root."""

from pathlib import Path

import pandas as pd

SRC, OUT = Path("reports/tables"), Path("report/tables")

# name: (columns to keep or None, headers or None, max rows)
SPEC = {
    "prep_missing": (None, ["Feature", "Missing"], None),
    "prep_outliers": (None, ["Rows", "IQR rule", "Isolation Forest"], None),
    "hypothesis_tests": (None, ["Question", "Test", "Statistic", "p", "Effect"], None),
    "model_metrics": (None, ["Model", "Valid. log loss", "Log loss", "Brier", "AUC"], None),
    "stability": (None, ["Metric", "Correlation", "Pairs"], None),
    "possession_start": (None, ["Possession starts after", "n", "Points", "TOV rate",
                                "3PA rate"], None),
    "sequence_rules": (None, ["Antecedent", "Then", "Support", "Conf.", "Lift"], 8),
    "cluster_choice": (None, ["k", "SSE", "Silhouette"], None),
    "cluster_methods": (None, ["Method", "Clusters", "Noise share", "ARI with k-means"], None),
    "regression_results": (None, ["Model", "MAE", "RMSE", "$R^2$", "Train", "Test"], None),
    "four_factors": (None, ["Factor edge", "Win rate per SD", "$R^2$", "Team seasons"], None),
    "association_single": (None, ["Antecedent", "Then", "Support", "Conf.", "Lift"], 12),
    "playoff_results": (["model", "cv_accuracy", "accuracy", "f1", "auc", "majority_accuracy"],
                        ["Model", "CV acc.", "Test acc.", "F1", "AUC", "Majority"], None),
    "classification_results": (["model", "TP", "TN", "FP", "FN", "accuracy", "precision",
                                "recall", "f1", "auc"],
                               ["Model", "TP", "TN", "FP", "FN", "Acc.", "Prec.", "Rec.", "F1",
                                "AUC"], None),
    "feature_sets": (None, ["Features", "Accuracy", "Log loss", "AUC"], None),
    "tuned_parameters": (None, ["Model", "Selected parameters"], None),
    "tuned_results": (None, ["Model", "Accuracy", "F1", "Log loss", "AUC", "McNemar p"], None),
    "shap_importance": (None, ["Feature (home minus away)", "Mean $|$SHAP$|$"], None),
    "wp_results": (None, ["Model", "Valid. log loss", "Log loss", "Brier", "AUC", "Acc."], None),
    "wp_by_stage": (None, ["Minutes", "Accuracy", "Brier"], None),
    "head_to_head": (None, ["Team", "OLY", "MAD", "PAM", "ULK", "ZAL", "HTA", "PAN", "BAR"], None),
    "head_to_head_total": (None, ["Team", "Code", "Games", "Win rate"], None),
    "time_series": (None, ["Season", "Points per team game", "Three-point share"], None),
    "forecast_errors": (None, ["Method", "MAE points", "MAE 3PA share"], None),
}


def escape(x) -> str:
    return str(x).replace("\\", "").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def cell(x) -> str:
    if isinstance(x, float):
        return f"{x:.0f}" if x == round(x) and abs(x) >= 2 else f"{x:.3f}"
    return escape(x)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (cols, heads, rows) in SPEC.items():
        d = pd.read_csv(SRC / f"{name}.csv")
        d = d[cols] if cols else d
        d = d.head(rows) if rows else d
        align = "".join("r" if pd.api.types.is_numeric_dtype(d[c]) else "l" for c in d)
        if name == "hypothesis_tests":
            align = "p{0.34\\linewidth}lrrp{0.22\\linewidth}"
        if name.endswith(("rules", "single")):
            align = "p{0.52\\linewidth}lrrr"
        body = [" & ".join(cell(v) for v in row) + r" \\" for row in d.itertuples(index=False)]
        tex = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(heads) + r" \\",
               r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]
        (OUT / f"{name}.tex").write_text("\n".join(tex) + "\n")

    for comp in ["euroleague", "eurocup"]:
        d = pd.read_csv(SRC / f"teams_{comp}.csv")
        for part, cols, heads in [
            ("rating", ["games", "win_rate", "off_rating", "def_rating", "net_rating"],
             ["G", "Win rate", "Off. rating", "Def. rating", "Net"]),
            ("factors", ["efg", "opp_efg", "tov_rate", "opp_tov_rate", "oreb_rate",
                         "opp_oreb_rate", "ft_rate", "opp_ft_rate"],
             ["eFG", "Opp. eFG", "TOV", "Opp. TOV", "OReb", "Opp. OReb", "FT", "Opp. FT"]),
        ]:
            digits = 1 if part == "rating" else 3
            body = []
            for r in d.to_dict("records"):
                values = [str(r[c]) if c == "games" else
                          f"{r[c]:.3f}" if c == "win_rate" else f"{r[c]:.{digits}f}"
                          for c in cols]
                body.append(" & ".join([escape(f"{r['team']} ({r['team_id']})"), *values])
                            + r" \\")
            (OUT / f"teams_{comp}_{part}.tex").write_text("\n".join(
                [rf"\begin{{tabular}}{{l{'r' * len(cols)}}}", r"\toprule",
                 " & ".join(["Team", *heads]) + r" \\", r"\midrule", *body,
                 r"\bottomrule", r"\end{tabular}"]) + "\n")

    styles = pd.read_csv(SRC / "team_styles.csv").set_index("style").T
    head = " & ".join(["Measure"] + [f"Style {c}" for c in styles.columns])
    body = [" & ".join([escape(i)] + [f"{v:.0f}" if i == "teams" else f"{v:.3f}" for v in r])
            + r" \\" for i, r in styles.iterrows()]
    (OUT / "team_styles_wide.tex").write_text("\n".join(
        [r"\begin{tabular}{lrrrr}", r"\toprule", head + r" \\", r"\midrule", *body,
         r"\bottomrule", r"\end{tabular}"]) + "\n")


if __name__ == "__main__":
    main()
