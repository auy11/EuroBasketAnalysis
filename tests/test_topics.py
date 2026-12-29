import pandas as pd

from hoops.topics import classification


def test_form_uses_only_earlier_games():
    games = pd.DataFrame({
        "competition": "EuroLeague", "season": 2020, "team_id": "T",
        "date": [f"2020-10-0{i}" for i in range(1, 8)], "game_id": list("abcdefg"),
        **{c: range(7) for c in classification.STATS},
    })
    out = classification.form(games, min_games=5)
    assert out["form_points"].iloc[:5].isna().all()
    assert out["form_points"].iloc[5] == 2  # mean of 0..4, without the sixth game


def test_confusion_metrics():
    out = classification.metrics([1, 1, 0, 0, 1], [1, 0, 0, 1, 1], [0.9, 0.4, 0.1, 0.6, 0.8])
    assert (out["TP"], out["TN"], out["FP"], out["FN"]) == (2, 1, 1, 1)
    assert out["accuracy"] == 0.6
    assert abs(out["f1"] - 2 / 3) < 1e-9
