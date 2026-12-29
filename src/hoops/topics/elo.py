"""Elo ratings over both competitions, updated game by game."""

import pandas as pd

from .common import load

HOME_EDGE, K, CARRY = 80, 20, 0.75


def ratings(games: pd.DataFrame) -> pd.DataFrame:
    """games must hold date, season, team_id_a, team_id_b, score_a, score_b.

    The returned ratings are those *before* each game. Between seasons a rating moves a
    quarter of the way back to 1500.
    """
    rating, last_season, rows = {}, {}, []
    for g in games.sort_values(["date", "game_id"]).itertuples():
        pre = []
        for team in (g.team_id_a, g.team_id_b):
            r = rating.get(team, 1500.0)
            if last_season.get(team, g.season) != g.season:
                r = 1500 + CARRY * (r - 1500)
            rating[team], last_season[team] = r, g.season
            pre.append(r)
        expected = 1 / (1 + 10 ** (-(pre[0] + HOME_EDGE - pre[1]) / 400))
        change = K * ((g.score_a > g.score_b) - expected)
        rating[g.team_id_a] += change
        rating[g.team_id_b] -= change
        rows.append((g.game_id, pre[0], pre[1], expected))
    return pd.DataFrame(rows, columns=["game_id", "elo_home", "elo_away", "elo_prob"])


def game_table() -> pd.DataFrame:
    head = load("header")
    head["date"] = head["date"].astype(str)
    for c in ["team_id_a", "team_id_b"]:
        head[c] = head[c].astype(str).str.strip()
    head = head.dropna(subset=["score_a", "score_b"])
    return head.merge(ratings(head), on="game_id")
