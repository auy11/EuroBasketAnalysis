"""Win probability of any game, minute by minute."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from hoops.config import PROCESSED

st.title("Win probability")
path = PROCESSED / "win_probability.pkl"
if not path.exists():
    st.info("No data yet. Run `python -m hoops.topics`, then reload this page.")
    st.stop()


@st.cache_data
def load():
    return pd.read_pickle(path)


d = load()
competition = st.sidebar.radio("Competition", sorted(d["competition"].unique()))
d = d[d["competition"] == competition]
season = st.sidebar.selectbox("Season", sorted(d["season"].unique(), reverse=True),
                              format_func=lambda s: f"{s}-{str(s + 1)[-2:]}")
d = d[d["season"] == season].sort_values(["date", "game_id"])
games = d.drop_duplicates("game_id").set_index("game_id")
game = st.selectbox("Game", games.index, format_func=lambda g: (
    f"{games.loc[g, 'date']}  {games.loc[g, 'team_a']} v {games.loc[g, 'team_b']}"))

g = d[d["game_id"] == game]
fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
axes[0].plot(g["minute"], g["p"], "o-", ms=3)
axes[0].axhline(0.5, color="grey", ls="--")
axes[0].set_ylim(0, 1)
axes[0].set_ylabel("Home win probability")
axes[1].bar(g["minute"], g["margin"], color="#31688e")
axes[1].set_ylabel("Home margin")
axes[1].set_xlabel("Minute")
st.pyplot(fig)
plt.close(fig)
st.caption("Seasons before 2024-25 were used to train the model, so their curves are in-sample.")
