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

Each service model shares the following inputs:

- calendar: hour, weekday, month, holiday;
- weather: temperature, precipitation, wet-last-hour;
- spatial/zone: zone ID, longitude, latitude, borough indicators.

The own-history variant uses the target service's 1/2/3/24/168-hour pickup
lags, rolling means, trends, nearby pickup counts, drop-offs and durations.
The both-services variant adds the same fields for the other service,
bringing the feature count from 27 to 38.

The team Release supplies the prepared features. The training workflow loads
the 2024 Parquet for final prediction after selecting model settings on 2023.
The forecasts use lagged observations available as each target hour arrives.

## Chronological model selection

Three regularized XGBoost configurations were compared separately for Yellow
and HVFHV with both services' histories. Each candidate uses a deterministic
200,000-row sample of available pre-validation 2023 history. Validation covers
July through November 2023. The own-history check reuses the selected
hyperparameters and the same fold dates and samples, with early stopping on
each validation month. Both final variants reuse the same per-service tree
count to isolate the feature-set difference.

| Service | Selected candidate | Mean validation log-MAE | Mean validation log-RMSE | Mean OOS R-squared | Trees |
|---|---|---:|---:|---:|---:|
| Yellow Taxi | Shallow regularized | 0.2084 | 0.3372 | 0.5290 | 498 |
| HVFHV | Deep regularized | 0.1623 | 0.2419 | 0.5275 | 388 |

Yellow uses depth 6, learning rate 0.07, minimum child weight 20, subsample
0.90, column subsample 0.80, alpha 0.05, and lambda 2.0. HVFHV uses depth 10,
learning rate 0.04, minimum child weight 25, subsample 0.80, column subsample
0.90, alpha 0.08, and lambda 2.5.

### Own-history validation check

| Service | Own-history mean log-MAE | Both-services mean log-MAE | Own-history mean log-RMSE | Both-services mean log-RMSE |
|---|---:|---:|---:|---:|
| Yellow Taxi | 0.208741 | 0.208374 | 0.335766 | 0.337199 |
| HVFHV | 0.162213 | 0.162276 | 0.241896 | 0.241899 |

Yellow's lower validation error depends on the metric. HVFHV's two variants
have nearly identical mean validation errors.

## Final 2024 test

The final variants use the same deterministic 1.5 million-row sample of 2023
and predict all 2,300,884 2024 zone-hour rows for each service.

Team MASE divides the model's full-2024 log-MAE by the fixed 2023
weekly-naive log-MAE in the manifest: 0.2395944 for Yellow and 0.2285211
for HVFHV. For the 2023 validation tables, each fold's scale uses its own
training window, beginning one week into 2023. The 2024 weekly-naive MAE
and the baseline-relative OOS R-squared use the 2,300,360 rows where that
year's weekly-naive prediction exists.

| Service | History | Log-MAE | Log-RMSE | Team MASE | OOS R-squared |
|---|---|---:|---:|---:|---:|
| Yellow Taxi | Own service | 0.240770 | 0.365938 | 1.004905 | 0.482046 |
| Yellow Taxi | Both services | 0.240211 | 0.365276 | 1.002575 | 0.483919 |
| HVFHV | Own service | 0.153495 | 0.226842 | 0.671690 | 0.580657 |
| HVFHV | Both services | 0.153383 | 0.226808 | 0.671197 | 0.580783 |

Adding the other service's history lowers 2024 log-MAE by 0.23% for Yellow
and 0.07% for HVFHV. The differences are small under the shared model settings.
Yellow's both-services MASE of 1.002575 puts its MAE about 0.26% above the
2023 scale. For context, the observed 2024 weekly-naive log-MAE was 0.296791
for Yellow and 0.228730 for HVFHV on rows with the baseline available.

The leading Yellow both-services gain features are its one-hour lag (0.612), 168-hour lag
(0.212), and 24-hour lag (0.078), followed by its rolling means. This supports
a demand pattern dominated by immediate, weekly, and daily persistence.

## Reproduction

    python XGBOOST_ZZ3417/train_xgboost.py --mode all --output XGBOOST_ZZ3417/team_hourly_results

The default sources are the team-hourly Release URLs. The committed
selected_config.json and result tables provide the selected parameters,
checksums, validation metrics, final metrics, and feature-importance values.
The [manifest](https://github.com/kc18184050/ml-ny-cars-proj/releases/download/team-hourly/manifest.json)
specifies the team's two 2023 scale values.
