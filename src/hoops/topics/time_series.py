"""Season series of scoring and three-point use, with walk-forward forecasts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .classification import team_games
from .common import figure, save


def season_series() -> pd.DataFrame:
    t = team_games()
    s = t.groupby("season")[["points", "three_points_attempted", "two_points_attempted"]].sum()
    games = t.groupby("season").size()
    out = pd.DataFrame({
        "points_per_team_game": s["points"] / games,
        "three_point_share": s["three_points_attempted"]
        / (s["three_points_attempted"] + s["two_points_attempted"]),
    })
    return out.iloc[:-1]  # the latest season is incomplete


def holt(y: np.ndarray) -> float:
    model = ExponentialSmoothing(y, trend="add", damped_trend=True,
                                 initialization_method="estimated")
    return float(model.fit().forecast(1)[0])


FORECASTS = {
    "Naive (last value)": lambda y: y[-1],
    "Drift": lambda y: y[-1] + (y[-1] - y[0]) / (len(y) - 1),
    "Linear trend": lambda y: np.polyval(np.polyfit(np.arange(len(y)), y, 1), len(y)),
    "Holt (damped trend)": holt,
}


def walk_forward(y: np.ndarray, forecast, last: int = 6) -> float:
    """Mean absolute error of one-step forecasts for the last seasons."""
    return float(np.mean([abs(forecast(y[:i]) - y[i]) for i in range(len(y) - last, len(y))]))


def main():
    s = season_series()
    save(s.reset_index(), "time_series.csv")
    save(pd.DataFrame([
        {"method": name, **{f"MAE {c}": walk_forward(s[c].to_numpy(), f) for c in s}}
        for name, f in FORECASTS.items()]), "forecast_errors.csv")
    _, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, c, title in zip(axes, s, ["Points per team per game", "Three-point share"],
                            strict=True):
        ax.plot(s.index, s[c], "o-")
        ax.set_title(title)
        ax.set_xticks(range(int(s.index.min()), int(s.index.max()) + 1, 3))
    figure("time_series.png")
