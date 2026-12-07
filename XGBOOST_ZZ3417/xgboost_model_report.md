# XGBoost Demand-Forecasting Report

## Executive summary

This report evaluates the XGBoost component of the NYC taxi-demand forecasting
project. The task is to forecast the log of one plus next-hour pickups for each
service type, taxi zone, and forecast hour. The final model uses official NYC
TLC Yellow, Green, and FHV trip records; it is trained on 2023 and evaluated
once on the untouched January 2024 holdout.

The selected XGBoost model achieves a January 2024 RMSE of 5.991 and MAE of
1.274. Relative to a correctly aligned weekly seasonal-naive benchmark, it
reduces RMSE from 9.155 to 5.991 and achieves an out-of-sample R-squared of
0.572. This is a strong result for the XGBoost project component.

## Professor-style assessment

If graded as an individual machine-learning component, this work merits an
estimated 91 out of 100, or A-minus.

| Criterion | Score | Assessment |
|---|---:|---|
| Problem framing and data | 17 / 20 | Clear zone-hour next-demand task using the course-required TLC sources. FHV coverage must be qualified because many FHV records lack a usable pickup zone. |
| Temporal validation | 18 / 20 | Five expanding-window folds and a later-period holdout are appropriate. Testing only January 2024 is credible but can be extended. |
| Modeling and tuning | 18 / 20 | Native categorical XGBoost, regularization, early stopping, and a compact chronological parameter search are sound. |
| Evaluation and diagnostics | 18 / 20 | Correct weekly baseline, MASE, service, borough, demand-band, and peak-period breakouts are reported. Multiple random seeds and uncertainty intervals remain future work. |
| Reproducibility and communication | 10 / 10 | Version-pinned dependency, deterministic seed, scripts, model artifact, predictions, and metrics are saved. |

The component should not be described as the overall best project model until
the shared historical-mean, linear, Lasso, and random-forest baselines are
evaluated on exactly the same January 2024 holdout.

## Data and forecast definition

The panel contains a row for each service type, taxi zone, and hour. The
forecast origin is the end of hour t. The model can therefore use completed
pickup and drop-off activity in hour t and predicts pickups during hour t plus
one.

The target is:

    log(1 + pickups in the following hour)

The cleaned feature table contains 7,355,980 complete rows after the target
and required history features are available. The final model uses 6,770,496
rows before training sampling; the January 2024 holdout contains 585,484 rows.

Raw data comprise Yellow, Green, and FHV monthly TLC Parquet files. FHV is
retained only when a record has a valid pickup timestamp and pickup zone.
Across the available FHV files, 3.80 million of 17.15 million source records
are retained, approximately 22 percent. Results for FHV should therefore be
interpreted as performance on locatable FHV trips, not all FHV trips.

## Features

The model uses:

- Current completed-hour pickup and drop-off counts.
- Pickup and drop-off lags of 1, 2, 3, 24, and 168 hours.
- Three-, 24-, and 168-hour lagged rolling pickup means and a recent trend.
- Forecast calendar variables: hour of day, day of week, month, and weekend.
- Categorical service type, taxi zone, and borough.

Current-hour aggregates are admissible because the operational forecast is
made after that hour closes. If the intended deployment instead forecasts at
the start of each hour, these current-hour features must be removed and the
target should be re-indexed accordingly.

## Temporal validation and hyperparameter search

Random train-test splitting is not used. Five expanding validation folds train
through June, July, August, September, and October 2023, then validate the
following month through November 2023.

Three regularized XGBoost configurations were compared with a 100,000-row
weighted balanced training sample per fold. Candidates were selected by mean
log-RMSE, matching the log-transformed training target.

| Candidate | Learning rate | Max depth | Min child weight | Mean log-RMSE | Mean MAE | Mean OOS R-squared |
|---|---:|---:|---:|---:|---:|---:|
| shallow_regularized | 0.07 | 6 | 20 | 0.3402 | 1.4053 | 0.4646 |
| medium_default | 0.05 | 8 | 10 | 0.3408 | 1.3875 | 0.4796 |
| deeper_regularized | 0.04 | 10 | 20 | 0.3437 | 1.3979 | 0.4722 |

The shallow_regularized configuration was selected because it has the lowest
mean log-RMSE. The median early-stopped tree count across the selected folds is
236. The final model retrains that configuration on a weighted balanced sample
of 1,000,000 rows from 2023.

## Correct benchmark alignment

For a forecast made at the end of hour t for pickups in hour t plus one, the
same-hour-last-week seasonal forecast is pickup demand in hour t minus 167.
This report uses that exact alignment. An earlier implementation incorrectly
used a 168-hour lag at time t, which corresponds to an hour that is one hour
too early for this target. The corrected metrics below supersede that earlier
comparison.

## Final January 2024 holdout results

| Metric | XGBoost | Weekly seasonal-naive benchmark |
|---|---:|---:|
| MAE | 1.274 | 1.759 |
| RMSE | 5.991 | 9.155 |
| MASE relative to weekly benchmark | 0.724 | 1.000 |
| OOS R-squared relative to weekly benchmark | 0.572 | 0.000 |
| Log-RMSE | 0.324 | Not optimized on log scale |

The model reduces holdout RMSE by approximately 35 percent and MAE by
approximately 28 percent versus the correctly aligned seasonal benchmark.

## Performance by service type

| Service type | MAE | RMSE | MASE | OOS R-squared |
|---|---:|---:|---:|---:|
| Yellow | 2.867 | 10.244 | 0.686 | 0.576 |
| Green | 0.166 | 0.698 | 0.827 | 0.457 |
| FHV | 0.780 | 1.451 | 0.883 | 0.296 |

Yellow taxi has the largest absolute error because it carries the most demand,
but it also shows the strongest relative improvement. FHV has the weakest
relative improvement, consistent with its limited pickup-zone coverage.

## Operational stress tests

| Segment | MAE | RMSE | MASE | OOS R-squared |
|---|---:|---:|---:|---:|
| Peak forecast hours | 1.573 | 6.603 | 0.727 | 0.564 |
| Off-peak forecast hours | 1.151 | 5.719 | 0.723 | 0.576 |
| Top demand decile | 9.573 | 18.738 | 0.709 | 0.560 |
| Remaining demand | 0.342 | 0.687 | 0.775 | 0.867 |

The model continues to beat the benchmark in the top demand decile, which is
the most relevant segment for vehicle repositioning. Absolute error remains
substantially larger at high demand, so operational recommendations should
include a buffer for peak periods.

## Feature-importance interpretation

Gain importance is dominated by the completed current-hour pickup count
(0.715), followed by the 168-hour pickup lag (0.130) and 24-hour pickup lag
(0.044). This pattern is plausible: immediate demand momentum, the weekly
cycle, and the daily cycle are the primary predictors of next-hour demand.
Feature importance is descriptive rather than causal.

## Limitations and next steps

1. Evaluate the shared historical-mean, linear, Lasso, and random-forest
   models on the identical January 2024 holdout before claiming model
   superiority.
2. Extend the final holdout to additional 2024 months if computing resources
   permit.
3. Add weather, holiday, and nearby-zone demand features, then conduct an
   ablation study to quantify their marginal value.
4. Report results across several sampling seeds or use bootstrap confidence
   intervals for the metric differences.
5. State the FHV location-coverage restriction explicitly in the final paper.

## Reproduction

Install the pinned dependencies:

    python -m pip install -r requirements.txt

Run the chronological hyperparameter search:

    python scripts/train_xgboost.py --mode tune --output artifacts/xgboost --tuning-max-train-rows 100000 --n-estimators 350 --early-stopping-rounds 40 --n-jobs 8

Train the final model and score the January 2024 holdout:

    python scripts/train_xgboost.py --mode final --output artifacts/xgboost --max-train-rows 1000000 --n-jobs 8

The run creates the model, predictions, tuning table, fold metrics, feature
importance, and subgroup metrics under artifacts/xgboost.

