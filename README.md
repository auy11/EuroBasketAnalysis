# The Anatomy of Winning in EuroLeague and EuroCup

How are games won? 9,053 games, 2007-08 to early 2026-27, studied at five levels:
**shot → possession → player → game → season.**

![Win probability](reports/figures/win_probability.png)

**Full article (IEEE format): [report/report.pdf](report/report.pdf)**

## Key results

| Level | Finding |
|---|---|
| Shot | AUC 0.667; shot selection persists between seasons (r = 0.77), shot making less (r = 0.40) |
| Possession | After a steal: 1.28 points; after an opponent's score: 1.09 |
| Player | Four overlapping types; next-season valuation RMSE 3.38 vs 3.83 baseline |
| Game, before tip-off | Accuracy about 0.65 vs 0.62 for "home wins"; ensembles do not help |
| Game, in progress | Win probability AUC 0.846 from margin, time and team strength |
| Season | Four factors explain 80% of win rate; effective FG% matters most |

## Team comparisons (2025-26)

Ratings, four factors, head-to-head records since 2016-17 and Elo history of named clubs.
Olympiacos led the EuroLeague with a net rating of +10.9; Fenerbahce had the best defence.

![Team ratings](reports/figures/team_ratings.png)

## Methods

Preprocessing, outlier detection, PCA, hypothesis tests, regression, classification, bagging,
boosting, stacking, neural networks, k-means, hierarchical clustering, DBSCAN, Apriori, time series
forecasting, Elo ratings, cross-validated tuning, McNemar test, SHAP.

## Run it

```bash
pip install -e ".[app,dev]"
# copy the data files into data/raw/ (see data/README.md)
python -m hoops                      # shot models
python -m hoops.topics               # everything else; takes several minutes
streamlit run app/streamlit_app.py   # shot charts and win probability
python report/make_tables.py         # refresh the report tables
pytest
```

Run one part with, for example, `python -m hoops.topics win_probability`
(`win_probability` needs `possessions` to have run first).

## Layout

```
src/hoops/           shot models and player metrics
src/hoops/topics/    one module per analysis
app/                 Streamlit app
report/              LaTeX report
reports/             figures and result tables
tests/               unit tests (no data needed)
```

## Limits

No defender, injury, budget or odds data. Association rules and four factors describe games after
the fact. See the report for the full list.

Data: [Euroleague & Eurocup Datasets](https://www.kaggle.com/datasets/babissamothrakis/euroleague-datasets)
on Kaggle, not included here. Code: MIT licence.
