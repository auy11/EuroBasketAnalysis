import numpy as np
import pandas as pd

from hoops import data, model, players


def raw_shots():
    return pd.DataFrame({
        "game_point_id": ["a", "b", "c"], "game_id": ["g"] * 3,
        "season_code": ["E2020"] * 3, "team_id": ["T  "] * 3,
        "player_id": ["P1   "] * 3, "player": ["X"] * 3,
        "action_id": ["DUNK", "3FGA", "FTM"], "points": [2, 0, 1],
        "coord_x": [0, 700, -1], "coord_y": [0, 0, -1], "minute": [1, 2, 3],
        "fastbreak": [1, 0, 0],
    })


def test_clean_drops_free_throws_and_leaky_columns():
    out = data.clean(raw_shots(), "EuroLeague")
    assert len(out) == 2
    assert not {"action_id", "points", "fastbreak"} & set(model.features(out).columns)
    assert out["value"].tolist() == [2, 3]
    assert out["player_id"].tolist() == ["P1", "P1"]


def test_shots_near_rim_look_identical():
    spots = pd.DataFrame({"coord_x": [0, 40, -60], "coord_y": [0, -10, 50]})
    out = data.add_geometry(spots)
    assert out["distance"].nunique() == 1
    assert out["angle"].nunique() == 1


def test_shrinkage_pulls_small_samples_harder():
    rng = np.random.default_rng(0)
    n = 40
    table = pd.DataFrame({"shots": [60] * n + [600], "making": [*rng.normal(0, 0.3, n), 0.3],
                          "noise": [1.3] * (n + 1)})
    table.loc[0, "making"] = 0.3
    out = players.shrink(table)
    assert abs(out["making_adj"].iloc[0]) < abs(out["making_adj"].iloc[-1]) <= 0.3


def test_step_up_needs_consecutive_seasons():
    table = pd.DataFrame({
        "competition": ["EuroCup", "EuroLeague", "EuroLeague"],
        "season": [2020, 2021, 2023], "player_id": ["p"] * 3, "shots": [200] * 3,
    })
    assert len(players.step_up(table)) == 1


def test_making_is_relative_to_the_league():
    shots = pd.DataFrame({"competition": "EuroLeague", "season": 2020,
                          "player_id": ["a", "a", "b", "b"], "player": ["A", "A", "B", "B"],
                          "made": [1, 1, 1, 0], "value": 2, "xp": 0.5})
    out = players.player_seasons(shots).set_index("player_id")
    assert np.isclose(out["making"].mean(), 0)
    assert out.loc["a", "making"] > 0
