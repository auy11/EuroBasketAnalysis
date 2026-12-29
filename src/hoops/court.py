"""FIBA half court in the data's coordinates (cm, basket at the origin)."""

import numpy as np
from matplotlib.patches import Arc, Circle, Rectangle

BASELINE = -157.5


def draw_court(ax, color="#2b2b2b", lw=1.2):
    style = dict(fill=False, color=color, lw=lw)
    ax.add_patch(Circle((0, 0), 22.5, **style))
    ax.add_patch(Rectangle((-245, BASELINE), 490, 580, **style))
    ax.add_patch(Arc((0, 580 + BASELINE), 360, 360, theta1=0, theta2=180, color=color, lw=lw))
    corner = np.sqrt(675**2 - 660**2)
    for x in (-660, 660):
        ax.plot([x, x], [BASELINE, corner], color=color, lw=lw)
    start = np.degrees(np.arccos(660 / 675))
    ax.add_patch(Arc((0, 0), 1350, 1350, theta1=start, theta2=180 - start, color=color, lw=lw))
    ax.plot([-750, 750], [BASELINE, BASELINE], color=color, lw=lw)
    ax.set_xlim(-750, 750)
    ax.set_ylim(BASELINE - 5, 900)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax
