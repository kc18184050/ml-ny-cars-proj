# XGBoost Report - team-hourly Release

## Objective

Forecast hourly NYC taxi demand for Yellow Taxi and HVFHV. The response for
each service is log(1 + pickups) at a zone and local NYC hour. Yellow and
HVFHV are evaluated with separate models so each uses the service-appropriate
target and weekly-naive benchmark.

## Shared data

This experiment uses the team's team-hourly GitHub Release:

| Split | File | Rows | SHA-256 |
|---|---|---:|---|
| Train and validation | nyc_taxi_hourly_2023.parquet | 2,294,596 | 79ebf26539407f6c2b04ac672056f68b5cdb91fa39e99fd0733dc741eb0acb61 |
| Final test | nyc_taxi_hourly_2024.parquet | 2,300,884 | 435fe3476b35ebdf3dc6e0a304d6b60d3b5c63779923ba54b9cab98babc672a1 |

The Release contains one row per taxi zone and hour. It provides the labels,
168-hour weekly-naive predictions, calendar/weather/spatial inputs, and
prepared Yellow/HVFHV demand features. Missing values in prepared duration or
edge-window fields are handled natively by XGBoost histogram trees.

## Features and leakage control

Each service model uses:

- calendar: hour, weekday, month, holiday;
- weather: temperature, precipitation, wet-last-hour;
- spatial/zone: zone ID, longitude, latitude, borough indicators;
- both services' 1/2/3/24/168-hour pickup lags, rolling means, trends, nearby
  pickup counts, drop-offs, and duration signals.

All features are supplied by the team Release's preprocessing pipeline. The
model never uses 2024 observations to tune parameters. The 2024 Parquet file
is accessed only after all 2023 candidate evaluations finish.

## Chronological model selection

Three regularized XGBoost configurations were compared separately for Yellow
and HVFHV. Every candidate uses a deterministic 200,000-row sample of the
available pre-validation 2023 history. Folds validate July through November
2023 and train only on earlier hours.

| Service | Selected candidate | Mean validation log-MAE | Mean validation log-RMSE | Mean OOS R-squared | Trees |
|---|---|---:|---:|---:|---:|
| Yellow Taxi | Shallow regularized | 0.2084 | 0.3372 | 0.5290 | 498 |
| HVFHV | Deep regularized | 0.1623 | 0.2419 | 0.5275 | 388 |

Yellow uses depth 6, learning rate 0.07, minimum child weight 20, subsample
0.90, column subsample 0.80, alpha 0.05, and lambda 2.0. HVFHV uses depth 10,
learning rate 0.04, minimum child weight 25, subsample 0.80, column subsample
0.90, alpha 0.08, and lambda 2.5.

## Final 2024 test

The final models fit on a deterministic 1.5 million-row sample of 2023 data
and predict all 2,300,884 2024 zone-hour rows.

| Service | Log-MAE | Log-RMSE | Weekly-naive MAE | MASE | OOS R-squared |
|---|---:|---:|---:|---:|---:|
| Yellow Taxi | 0.2402 | 0.3653 | 0.2968 | 0.8094 | 0.4839 |
| HVFHV | 0.1534 | 0.2268 | 0.2287 | 0.6706 | 0.5808 |

Both models improve on the weekly-naive baseline. The Yellow model lowers
log-MAE by about 19.1%, while the HVFHV model lowers it by about 33.0%.

The leading Yellow gain features are its one-hour lag (0.612), 168-hour lag
(0.212), and 24-hour lag (0.078), followed by its rolling means. This supports
a demand pattern dominated by immediate, weekly, and daily persistence.

## Reproduction

    python XGBOOST_ZZ3417/train_xgboost.py --mode all --output XGBOOST_ZZ3417/team_hourly_results

The default sources are the team-hourly Release URLs. The committed
selected_config.json and result tables provide all selected parameters,
checksums, validation metrics, final metrics, and feature-importance values.
