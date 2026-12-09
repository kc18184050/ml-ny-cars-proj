# NYC Taxi-Demand Project — Five-Branch Comparison

## Scope

This report synchronizes the five active project branches at the following
commits:

| Branch | Commit | Component |
|---|---|---|
| historical_mean | 97b3ea3 | Historical-mean baseline and shared panel |
| Linear-Regression | 10eadef | OLS and Ridge |
| Lasso | 76a8f09 | Lasso |
| XGBOOST_ZZ3417 | 05ddb39 | XGBoost |
| main | 8ae39a8 | Random Forest |

## Shared-data status

Historical Mean, Linear Regression, Lasso, and XGBoost are now aligned on the
same TLC-derived hourly-demand panel:

- Yellow Taxi and High-Volume For-Hire Vehicles (HVFHV);
- January 2023 through December 2024;
- target: log(1 + pickups) for a taxi zone and target hour;
- five expanding validation folds from July through November 2023;
- final test: all 2024;
- daylight-saving repeated hour excluded;
- weekly baseline: same zone, same service, 168 hours earlier.

The shared Parquet file has SHA-256
e2139c5a4acba61f86121a77a0dfacd5fe9c4f9bdfb99cc54656e1e698ff98b4.
Lasso and XGBoost use an identical complete-lag final cohort of 2,299,312
observations per service (4,598,624 total). Linear Regression uses the same
panel and time splits, while Historical Mean retains a slightly broader cohort
because it does not require lagged predictors.

Random Forest uses the same underlying TLC Yellow/HVFHV sources and the same
2023 training/2024 testing calendar, but it independently builds features. It
adds a December 2022 warm-up period, weather, drop-off, and spatial inputs.
Therefore its score is useful context, but it is not a strict same-feature
comparison with the shared-panel models.

## Method summary

| Component | Core predictors |
|---|---|
| Historical Mean | Zone, day-of-week, and hour-of-day seasonal averages |
| Ridge / OLS | Zone/hour/day categories and lagged log demand |
| Lasso | Sparse linear model with matched and expanded lag/calendar features |
| XGBoost | 1/2/3/24/168-hour lags, calendar, service, zone, and borough; pooled across services |
| Random Forest | Demand and drop-off history, nearby demand, calendar, weather, and spatial features |

## 2024 results

All values below are log-demand metrics. For the first four components, lower
MAE/RMSE/MASE is better and the rows are comparable on the shared data design.
The Random Forest row uses its best published variant for each service
(Yellow: both-service history; HVFHV: own-service history).

| Model | Yellow MAE | Yellow RMSE | Yellow MASE | HVFHV MAE | HVFHV RMSE | HVFHV MASE |
|---|---:|---:|---:|---:|---:|---:|
| Historical Mean | 0.2707 | 0.4284 | 1.1300 | 0.1917 | 0.2828 | 0.8390 |
| Ridge | 0.2693 | 0.4070 | 1.1242 | 0.1843 | 0.2688 | 0.8067 |
| Lasso | 0.2674 | 0.4089 | 1.1160 | 0.1843 | 0.2690 | 0.8067 |
| XGBoost | **0.2472** | **0.3769** | **0.8329** | **0.1646** | **0.2410** | **0.7201** |
| Random Forest, not strict same-feature comparison | 0.2517 | 0.3730 | 1.0507 | 0.1692 | 0.2490 | 0.7402 |

## Findings

1. XGBoost is the strongest directly comparable model. Against Lasso, its
   log-MAE is lower by 7.6% for Yellow Taxi and 10.7% for HVFHV.
2. XGBoost also improves substantially over the weekly seasonal baseline:
   pooled 2024 log-MAE is 0.2059 versus 0.2627, MASE is 0.7838, and
   baseline-relative OOS R-squared is 0.4749.
3. The 168-hour, one-hour, and 24-hour pickup lags dominate XGBoost gain,
   indicating weekly, short-run, and daily demand cycles are the main signal.
4. Random Forest is competitive, but its additional weather, spatial, and
   drop-off inputs mean any advantage or deficit cannot be assigned solely to
   the model family.

## Recommendation for the final project

Use Historical Mean as the interpretable baseline, Ridge/Lasso as transparent
linear benchmarks, and XGBoost as the primary shared-panel nonlinear model.
Report Random Forest separately as an enriched-feature experiment. Keep the
data-alignment note in the final report so the comparison remains credible.

## Reproducibility links

- Shared baseline and panel: historical_mean branch
- Linear benchmark: Linear-Regression branch
- Sparse benchmark: Lasso branch
- Nonlinear shared-panel model and artifacts: XGBOOST_ZZ3417/aligned_results
- Enriched-feature model: main/random-forest
