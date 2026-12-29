"""Figures for the README."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

from .config import FIGURES  # noqa: E402
from .court import draw_court  # noqa: E402


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def shot_value_map(shots):
    fig, ax = plt.subplots(figsize=(8, 6))
    points = shots["made"] * shots["value"]
    hb = ax.hexbin(shots["coord_x"], shots["coord_y"], C=points, gridsize=(36, 22),
                   extent=(-750, 750, -160, 900), mincnt=80, cmap="RdYlBu_r",
                   vmin=0.7, vmax=1.4)
    draw_court(ax)
    fig.colorbar(hb, ax=ax, shrink=0.7, label="Points per shot")
    ax.set_title("What a shot is worth, by location")
    _save(fig, "shot_value_map.png")


def three_point_trend(shots):
    share = shots.assign(three=shots["value"] == 3).groupby(
        ["season", "competition"])["three"].mean().unstack()
    share = share[share.index < share.index.max()]  # latest season is incomplete
    fig, ax = plt.subplots(figsize=(8, 4))
    (share * 100).plot(ax=ax, marker="o")
    ax.set_ylabel("Three-pointers, % of field-goal attempts")
    ax.set_xlabel("Season (start year)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(title="")
    _save(fig, "three_point_trend.png")


def calibration(y, p):
    true, pred = calibration_curve(y, p, n_bins=15, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0.2, 0.8], [0.2, 0.8], "--", color="grey", label="Perfect")
    ax.plot(pred, true, "o-", label="Model, test seasons")
    ax.set_xlabel("Predicted make probability")
    ax.set_ylabel("Observed make rate")
    ax.legend()
    _save(fig, "calibration.png")


def stability(table):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels = {"xpps": "Shot quality", "making": "Shot making", "pps": "Points per shot"}
    ax.barh([labels[m] for m in table["metric"]], table["correlation"], color="#31688e")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Correlation with the same player's next season")
    _save(fig, "stability.png")
