from hoops.topics.possessions import game_possessions


def test_offensive_rebound_keeps_possession_and_score_switches_it():
    plays = [("A", "2FGA", 1), ("A", "O", 1), ("A", "2FGM", 1), ("B", "3FGA", 1),
             ("A", "D", 1), ("A", "TO", 2)]
    out = game_possessions(plays)
    assert [p["team_id"] for p in out] == ["A", "B", "A"]
    assert out[0]["points"] == 2 and out[0]["off_rebound"]
    assert out[1]["start"] == "opponent score"
    assert out[2]["start"] == "defensive rebound" and out[2]["turnover"]
