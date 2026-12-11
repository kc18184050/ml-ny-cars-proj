# XGBoost Report - team-hourly Release

## Objective

Forecast hourly NYC taxi demand for Yellow Taxi and HVFHV. The response for
each service is log(1 + pickups) at a zone and local NYC hour. Yellow and
HVFHV are evaluated with separate models so each uses the service-appropriate
target and weekly-naive benchmark.

## IEOR 4525 assignment coverage

| Handout section | Evidence |
|---|---|
| 1. Prediction problem | Next-hour log-pickup target and all listed feature families. The feature section defines and justifies the time windows. |
| 2. Models | XGBoost experiments cover all eight named hyperparameters. See the one-at-a-time sensitivity section. |
| 3. Cross-validation | Five expanding-window folds validate in July through November 2023. Final evaluation covers the entire 2024 test file. |
| 4. Evaluation | Log-MAE, log-RMSE, seasonal MASE, subgroup errors and unusually busy periods. The report also compares training windows and own-service versus both-service history. |

Section 5 designates vehicle repositioning as an optional operations research
extension. [Official NYC Cabs project handout](https://courseworks2.columbia.edu/courses/252689/files/folder/project/NYC%20cabs?preview=29229814)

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

For target hour t, the 3-hour pickup mean captures recent demand changes
and the 24-hour mean smooths variation over a full day. The trend is the
pickup count from hour t-1 minus that 24-hour mean, so it measures the latest
hour against its recent level. Nearby demand sums the preceding hour's
pickups in the five geographically nearest zones. This captures short-run
spatial spillovers using a fixed neighborhood. Drop-offs in hour t-1
represent recent inbound activity. Mean duration for trips completed in
the previous three hours provides a congestion proxy. Weather uses station
reports from the preceding hour. The shared preprocessing defines the
[neighborhoods and weather](https://github.com/kc18184050/ml-ny-cars-proj/blob/8ae39a87e8fc5f051d9f3ddd373276c2541f34d3/random-forest/taxi_rf.py#L148-L180)
and the [demand feature windows](https://github.com/kc18184050/ml-ny-cars-proj/blob/8ae39a87e8fc5f051d9f3ddd373276c2541f34d3/random-forest/taxi_rf.py#L338-L353).

The team Release supplies the prepared features, and the training workflow
loads the 2024 file for final prediction after selecting model settings on
2023. Each forecast uses trip and weather observations recorded before the
target hour, alongside geographic and calendar data.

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
In the shared 2023 panel, the Pearson correlation of same-zone, same-hour
log-pickups across services is 0.492. The small forecast gains indicate
that the other service's history adds limited information once the target
service's own lags and shared predictors are included.
[Team correlation results](https://github.com/kc18184050/ml-ny-cars-proj/blob/06a846c6d4909ed037ec7d8dd98eef1852f00a01/linear_regression/results/service_correlation.csv)

Yellow's both-services MASE of 1.002575 puts its MAE about 0.26% above the
2023 scale. For context, the observed 2024 weekly-naive log-MAE was 0.296791
for Yellow and 0.228730 for HVFHV on rows with the baseline available.

The leading Yellow both-services gain features are its one-hour lag (0.612), 168-hour lag
(0.212), and 24-hour lag (0.078), followed by its rolling means. This supports
a demand pattern dominated by immediate, weekly, and daily persistence.

## Reproduction

    python XGBOOST_ZZ3417/train_xgboost.py --mode all --output XGBOOST_ZZ3417/team_hourly_results
    python XGBOOST_ZZ3417/run_diagnostics.py --experiment benchmark
    python XGBOOST_ZZ3417/run_diagnostics.py --experiment sweep

The default sources are the team-hourly Release URLs. The committed
selected_config.json and result tables provide the selected parameters,
checksums, validation metrics, final metrics, and feature-importance values.
The [manifest](https://github.com/kc18184050/ml-ny-cars-proj/releases/download/team-hourly/manifest.json)
specifies the team's two 2023 scale values.

## Error breakdown

The subgroup evaluation covers Yellow and HVFHV, with both own-history
and both-services models. Groups use the five boroughs, 24 local target
hours, four observed demand levels and a separate unusually busy flag.
The lower and upper demand cutoffs are the 33rd and 67th percentiles of
positive 2023 counts, using the higher observation at each quantile.
Unusually busy starts at the 95th percentile of positive 2023 counts.
The observed 2024 count assigns error slices after prediction.

| Target | Low maximum | Medium maximum | Unusually busy starts at |
|---|---:|---:|---:|
| Yellow Taxi | 2 | 27 | 204 |
| HVFHV | 40 | 112 | 319 |

Zero demand is its own group. High demand exceeds the medium maximum.
For each slice, the results report row count, log-MAE, log-RMSE, team MASE
and signed log bias (prediction minus outcome). See
[subgroup results](team_hourly_results/test_subgroups.csv) and
[training thresholds](team_hourly_results/demand_thresholds.csv).

The both-services results highlight different error patterns by service.
The busiest observations have smaller log-MAE than ordinary observations
but negative signed bias for both services. A smaller error on the log
scale can still correspond to substantial errors in absolute pickups.

| Slice with largest log-MAE, or busy group | Yellow Taxi | HVFHV |
|---|---|---|
| Borough | Brooklyn (0.3222) | Staten Island (0.2233) |
| Local target hour | 07:00 (0.3073) | 03:00 (0.2277) |
| Demand level | Medium (0.4772) | Low (0.2377) |
| Unusually busy | MAE 0.1282, bias -0.0745 (50,251 rows) | MAE 0.1010, bias -0.0425 (112,223 rows) |

## Training-window benchmark

The both-services models use October-December, July-December and
January-December 2023 training windows. The test set, feature set, number
of trees and hyperparameters are fixed within each service. The 3- and
6-month models fit all 578,234 and 1,156,730 eligible rows. The 12-month
model uses the published deterministic 1,500,000-row sample from
2,294,596 eligible rows. Window comparisons reflect both additional
historical coverage and differences in fitted sample size.

Fit and prediction times include feature assembly for their respective
phases. Peak resident set size (RSS) is process-wide and sampled every
50 ms. The artifact includes additional RSS above each phase's start
and the numbers of eligible, fitted and evaluated rows. Timing is a
single-run measurement with eight model threads and concurrent sweep
work on the same machine. See
[training-window results](team_hourly_results/training_window_benchmark.csv).

| Target | Months | Log-MAE | Log-RMSE | Fit s | Predict s | Fit peak MiB | Predict peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yellow Taxi | 3 | 0.242202 | 0.365715 | 30.4 | 10.8 | 2233 | 2557 |
| Yellow Taxi | 6 | 0.240323 | 0.366186 | 62.9 | 11.1 | 2332 | 2358 |
| Yellow Taxi | 12 | 0.240211 | 0.365276 | 79.4 | 9.1 | 3211 | 3455 |
| HVFHV | 3 | 0.156832 | 0.231764 | 40.7 | 13.4 | 2864 | 2907 |
| HVFHV | 6 | 0.154522 | 0.227961 | 73.3 | 13.9 | 3261 | 3393 |
| HVFHV | 12 | 0.153383 | 0.226808 | 96.4 | 14.0 | 3919 | 3913 |

Yellow gained 0.000112 log-MAE from six to twelve months. HVFHV gained
0.001139 over the same expansion, and its log-RMSE improved at each
larger window. The twelve-month fits had the lowest test MAE for both
services and the highest recorded fit times and fit peak RSS.

## One-at-a-time hyperparameter sensitivity

For each service, one setting at a time changes around the published
both-services control. Each axis includes two alternatives and its
control. All fits use the same 100,000-row sample drawn from January-October
2023, the same seed, and all 188,378 rows of November 2023 for validation.
The tree-count comparison evaluates prefixes of the same boosting run.
The sweep describes local sensitivity on one fold. The published final
configuration continues to use the five-fold selection procedure.

| Setting | Role in the model |
|---|---|
| Number of trees | More boosting rounds can reduce underfitting but add compute and can eventually overfit. |
| Learning rate | Shrinks each tree's contribution. Lower rates often need more rounds, so holding the tree count fixed can penalize them. |
| Maximum depth | Controls how many conditions a tree can combine, including interactions across zone, hour and recent demand. Deep trees can fit sparse patterns. |
| Minimum child weight | Sets the minimum Hessian mass in a child. For squared error and unit weights this acts like a minimum number of training rows supporting a split. |
| Row subsampling | Controls what fraction of rows each tree sees. Lower values add randomness and can stabilize or weaken learned patterns. |
| Column subsampling | Controls what fraction of predictors each tree sees. Lower values diversify trees but can hide strong demand lags from individual splits. |
| L1 regularization (alpha) | Penalizes absolute leaf weights, allowing weak leaf adjustments to shrink to zero. |
| L2 regularization (lambda) | Penalizes squared leaf weights, shrinking large leaf predictions smoothly. |

The [sweep results](team_hourly_results/hyperparameter_sweeps.csv) contain
each tested value, the control value, cohort sizes and validation MAE/RMSE.

| Setting | Yellow best tested value | Change in Yellow log-RMSE | HVFHV best tested value | Change in HVFHV log-RMSE |
|---|---:|---:|---:|---:|
| Number of trees | 249 | -0.001154 | 388 | 0.000000 |
| Learning rate | 0.035 | -0.001998 | 0.04 | 0.000000 |
| Maximum depth | 8 | -0.000914 | 10 | 0.000000 |
| Minimum child weight | 50 | -0.003348 | 50 | -0.000184 |
| Row subsampling | 1.0 | -0.002038 | 0.80 | 0.000000 |
| Column subsampling | 1.0 | -0.005805 | 0.90 | 0.000000 |
| L1 regularization | 0.25 | -0.002137 | 0.08 | 0.000000 |
| L2 regularization | 2.0 | 0.000000 | 6.0 | -0.000052 |

Each change is the best tested log-RMSE minus the control log-RMSE for
that service (Yellow 0.350999, HVFHV 0.265046). For Yellow, learning
rate had the widest observed range and using all columns gave the
largest improvement over the control. HVFHV retained its control value
on six of the eight axes and the other two improvements were under
0.0002. Each row is an independent experiment. Combining the winning
settings would require a separate training and validation experiment.
