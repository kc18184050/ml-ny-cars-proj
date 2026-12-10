# Linear Regression for NYC Taxi Demand Forecasting

**IEOR 4525 · Yang (Diana) Chu**

This part of the project forecasts next-hour pickup demand by NYC taxi zone using ordinary least squares (OLS) and Ridge. We fit separate models for Yellow Taxi and high-volume for-hire vehicles (HVFHV). The target is the natural log of one plus pickups.

## Shared data and features

We use the [team-hourly release](https://github.com/kc18184050/ml-ny-cars-proj/releases/tag/team-hourly). It contains 2,294,596 zone-hours in 2023 and 2,300,884 in 2024. Each linear model uses every 2024 row. We read the lagged predictors directly from the release instead of recreating them from the older historical-mean panel. We apply log(1 + count) to the pickup lags, as in the original notebook.

The smaller model uses zone, hour, weekday, and the 1-, 24-, and 168-hour pickup lags. The full model also uses the 2- and 3-hour lags, rolling demand, month, holidays, borough, coordinates, nearby pickups, weather, drop-offs, and recent completed-trip duration. The 3-hour average responds to recent changes, while the 24-hour average gives a more stable reference. The previous hour's drop-offs capture recent vehicle arrivals, and the recent completed-trip duration is used as a proxy for congestion. We never include the actual pickup count from the hour being predicted.

## Training and evaluation

We one-hot encode zone and calendar categories, fill missing numeric values with training medians, and standardize numeric features. This avoids giving a larger Ridge penalty to variables just because of the units they are measured in. Each validation month is trained only on earlier 2023 data. The five validation months are July through November. An unseen month in a validation or short training-window experiment uses the training reference-month encoding. The Ridge alpha is selected by the lowest mean validation MAE for each service and feature set.

We report log MAE, log RMSE, and weekly MASE. Weekly MASE divides the test log MAE by that service's 2023 weekly-naive MAE from the release manifest. The weekly naive forecast uses the same zone and local hour one week earlier. It is not available on every 2024 row, so we also provide a matched-row comparison when comparing directly with that baseline. The headline model scores keep the full test cohort.

## 2024 test results

| Target | Model | Inputs | Log MAE | Log RMSE | Weekly MASE | Alpha |
|---|---|---|---:|---:|---:|---:|
| Yellow Taxi | OLS | Full own history | 0.2711 | 0.3979 | 1.1317 | 0 |
| Yellow Taxi | Ridge | Full own history | 0.2713 | 0.3994 | 1.1325 | 10000 |
| Yellow Taxi | OLS | Full both histories | 0.2711 | 0.3948 | 1.1315 | 0 |
| Yellow Taxi | Ridge | Full both histories | 0.2719 | 0.3960 | 1.1348 | 10000 |
| HVFHV | OLS | Full own history | 0.1820 | 0.2635 | 0.7963 | 0 |
| HVFHV | Ridge | Full own history | 0.1820 | 0.2635 | 0.7962 | 10 |
| HVFHV | OLS | Full both histories | 0.1816 | 0.2628 | 0.7948 | 0 |
| HVFHV | Ridge | Full both histories | 0.1816 | 0.2628 | 0.7948 | 10 |

## What we found

- **Yellow Taxi.** Adding pickup history made the biggest difference in validation. OLS log MAE fell from 0.4188 with calendar features alone to 0.2810 with the previous-hour lag, then to 0.2335 with three lags. For Yellow Taxi, using the same full own-service features, Ridge lowered mean validation log MAE from 0.2336 to 0.2325 compared with OLS, but its 2024 test log MAE was slightly higher (0.2713 versus 0.2711). On the 2024 test set, expanding Ridge from three lags to the full both-service inputs raised log MAE from 0.2698 to 0.2719 but lowered log RMSE from 0.4075 to 0.3960. The richer model did not improve the average absolute error, but it did better on the metric that gives more weight to larger errors.
- **HVFHV.** The full own-service Ridge model reduced test log MAE from 0.1853 to 0.1820 compared with the three-lag Ridge model. Adding Yellow Taxi history lowered it slightly further to 0.1816. OLS and Ridge were nearly tied on the full feature sets, so the larger gain came from adding information rather than regularizing the coefficients.
- **Cross-service history.** The same-zone, same-hour Pearson correlation between the two services' log pickups was 0.4916 in 2023. They often move together, but that alone does not mean one service's history improves forecasts for the other. The 2024 test shows a small improvement for HVFHV and a small increase in log MAE for Yellow Taxi when the other service's history is added.

## Error breakdown and training cost

- **Yellow Taxi.** We define a busy zone-hour as 204 or more pickups using the 95th percentile of positive 2023 counts. Own-service Ridge had log MAE 0.2048 across 50,251 busy 2024 zone-hours. Training on the most recent 3, 6, and 12 months of 2023 gave test log MAEs of 0.2751, 0.2736, and 0.2713, respectively.
- **HVFHV.** We define a busy zone-hour as 319 or more pickups using the 95th percentile of positive 2023 counts. Own-service Ridge had log MAE 0.1364 across 112,223 busy 2024 zone-hours. Training on the most recent 3, 6, and 12 months of 2023 gave test log MAEs of 0.1829, 0.1831, and 0.1820, respectively.

The output tables also show errors by borough, hour, and demand level. The training-window experiment changes both how much data we use and how recent the data are, so the results do not isolate a pure sample-size effect. Runtime includes preprocessing, and memory is sampled process RSS on one machine. Both peak memory and increase over the start of each phase are reported.

## Reproduce

1. Install the packages with `python -m pip install -r requirements.txt`.
2. Open [Linear Regression.ipynb](Linear%20Regression.ipynb) in Jupyter and run it from this directory (Python 3.11 or newer). The first cell downloads and verifies the three release assets. If you downloaded the two Parquet files and `manifest.json` yourself, place all three in `data/` next to the notebook.
## Output files

| File | Contents |
|---|---|
| [test_scores.csv](test_scores.csv) | Four-row Ridge summary for the team |
| [results/overall_test_scores.csv](results/overall_test_scores.csv) | OLS and Ridge scores for the three-lag and full-feature models |
| [results/validation_by_fold.csv](results/validation_by_fold.csv) | Monthly validation errors used to choose Ridge alpha |
| [results/subgroup_test_scores.csv](results/subgroup_test_scores.csv) | Test errors by borough, hour, demand level, and busy-period status |
| [results/training_window_benchmark.csv](results/training_window_benchmark.csv) | Accuracy, time, and memory for the 3-, 6-, and 12-month training windows |

Use these results for comparisons on the team release. Scores from the older historical-mean panel use a different test cohort and should be kept separate.
