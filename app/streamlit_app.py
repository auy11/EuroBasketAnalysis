"""Player shot charts: streamlit run app/streamlit_app.py"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from hoops.config import PROCESSED, TABLES
from hoops.court import draw_court

st.set_page_config(page_title="Euro shot quality", layout="wide")
st.title("Euro shot quality")


@st.cache_data
def load():
    return pd.read_pickle(PROCESSED / "shots.pkl"), pd.read_csv(TABLES / "player_seasons.csv")


if not (PROCESSED / "shots.pkl").exists():
    st.info("No processed data yet. Run `python -m hoops`, then reload this page.")
    st.stop()

shots, table = load()
competition = st.sidebar.radio("Competition", ["EuroLeague", "EuroCup"])
seasons = sorted(table.loc[table["competition"] == competition, "season"].unique(), reverse=True)
season = st.sidebar.selectbox("Season", seasons, index=min(1, len(seasons) - 1),
                              format_func=lambda s: f"{s}-{str(s + 1)[-2:]}")
min_shots = st.sidebar.slider("Minimum shots", 20, 300, 100, step=10)

pool = table[(table["competition"] == competition) & (table["season"] == season)
             & (table["shots"] >= min_shots)].sort_values("making_adj", ascending=False)
if pool.empty:
    st.warning("No player has that many shots. Lower the minimum.")
    st.stop()

name = st.selectbox("Player", sorted(pool["player"]))
row = pool[pool["player"] == name].iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Shots", int(row["shots"]))
c2.metric("Points per shot", f"{row['pps']:.2f}")
c3.metric("Expected points per shot", f"{row['xpps']:.2f}")
c4.metric("Shot making, adjusted", f"{row['making_adj']:+.2f}")

mine = shots[(shots["competition"] == competition) & (shots["season"] == season)
             & (shots["player_id"] == row["player_id"])]
fig, ax = plt.subplots(figsize=(8, 5.5))
for made, marker, color, label in [(1, "o", "#1a7f5a", "Made"), (0, "x", "#c2452d", "Missed")]:
    part = mine[mine["made"] == made]
    ax.scatter(part["coord_x"], part["coord_y"], marker=marker, c=color, s=24,
               alpha=0.7, label=label)
draw_court(ax)
ax.legend(loc="upper right", frameon=False)
left, right = st.columns([3, 2])
left.pyplot(fig)
plt.close(fig)
right.subheader("Leaderboard")
right.dataframe(pool[["player", "shots", "xpps", "making_adj"]], hide_index=True, height=420)
