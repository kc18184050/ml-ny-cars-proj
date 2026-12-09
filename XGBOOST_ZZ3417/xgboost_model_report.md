# XGBoost Report — Aligned Shared-Panel Experiment

## Data and task alignment

This revision uses the exact hourly-demand panel produced in the
historical_mean branch and consumed by the Linear Regression and Lasso
components. The Parquet file has SHA-256
e2139c5a4acba61f86121a77a0dfacd5fe9c4f9bdfb99cc54656e1e698ff98b4.

The source contains 4,596,004 NYC taxi-zone/hour records from January 2023
through December 2024. It covers only the two group services: Yellow Taxi and
High-Volume For-Hire Vehicles (HVFHV). The XGBoost preprocessing converts the
wide panel to 9,096,640 complete service-zone/hour modeling records after
excluding repeated daylight-saving hours and rows without all required lags.

Each row forecasts log(1 + pickups) during the hour identified by datetime.
Inputs use only earlier observations: 1-, 2-, 3-, 24-, and 168-hour pickup
lags, calendar fields, zone, borough, and service. No current target-hour
pickup count is used. The weekly seasonal baseline is the same service-zone
observation 168 hours earlier.

## Validation protocol

- Training data: 2023 only.
- Expanding validation: July, August, September, October, and November 2023;
  every fold trains strictly before its validation month.
- Final test: all 2024 observations, untouched until model selection.
- Metrics: MAE and RMSE on log-demand, MASE and OOS R-squared against the
  weekly seasonal baseline. Pickup-scale errors are also recorded for context.

This protocol aligns the XGBoost model with the Historical Mean, Ridge, and
Lasso components. The aligned_results directory is the authoritative artifact
set for this branch.

## Model selection

Three compact XGBoost configurations were evaluated with a 100,000-row,
class-balanced training sample per fold.

| Candidate | Mean log-MAE | Mean log-RMSE | Mean OOS R-squared | Median trees |
|---|---:|---:|---:|---:|
| Shallow regularized | **0.1979** | **0.3059** | **0.4966** | 339 |
| Medium default | 0.1992 | 0.3103 | 0.4845 | 201 |
| Deeper regularized | 0.2027 | 0.3164 | 0.4658 | 145 |

The selected model uses depth 6, learning rate 0.07, minimum child weight 20,
subsample 0.90, column subsample 0.80, alpha 0.05, lambda 2.0, and 339 trees.

## Final 2024 test

The final fit uses a class-balanced one-million-row sample from the complete
2023 training set and evaluates 4,598,624 2024 service-zone/hour rows. This
is exactly the combined Lasso final-test cohort: 2,299,312 rows for each
service.

| Metric | XGBoost | Weekly seasonal baseline |
|---|---:|---:|
| Log-demand MAE | **0.2059** | 0.2627 |
| Log-demand RMSE | **0.3163** | 0.4365 |
| MASE | **0.7838** | 1.0000 |
| OOS R-squared | **0.4749** | 0.0000 |
| Pickup MAE | 7.5687 | 11.4640 |
| Pickup RMSE | 18.3455 | 29.7424 |

The model improves on the seasonal baseline by roughly 22% in log-demand MAE
and explains 47.5% of the baseline-relative out-of-sample squared error.

## Service-level comparison on the shared cohort

The shared 2024 cohort has 2,299,312 rows for each service. The table below
uses identical log-demand metrics and the same weekly-baseline definition as
the Historical Mean, Ridge, and Lasso components.

| Service | Model | Log-MAE | Log-RMSE | MASE |
|---|---|---:|---:|---:|
| Yellow | Historical Mean | 0.2707 | 0.4284 | 1.1300 |
| Yellow | Ridge | 0.2693 | 0.4070 | 1.1242 |
| Yellow | Lasso | 0.2674 | 0.4089 | 1.1160 |
| Yellow | XGBoost | **0.2472** | **0.3769** | **0.8329** |
| HVFHV | Historical Mean | 0.1917 | 0.2828 | 0.8390 |
| HVFHV | Ridge | 0.1843 | 0.2688 | 0.8067 |
| HVFHV | Lasso | 0.1843 | 0.2690 | 0.8067 |
| HVFHV | XGBoost | **0.1646** | **0.2410** | **0.7201** |

The XGBoost service-level test metrics are in
aligned_results/metrics_by_service.csv. The Random Forest branch uses the same
underlying TLC services and calendar period, but it independently constructs
features with a December 2022 warm-up plus weather, drop-off, and spatial
inputs; its scores should therefore be reported separately rather than treated
as a strict same-feature comparison.

The three largest gain features are the 168-hour pickup lag (0.650), the
one-hour pickup lag (0.226), and the 24-hour pickup lag (0.114), which is
consistent with strong weekly, short-term, and daily demand patterns.

## Reproduction

Run from the repository root:

    python -m pip install -r XGBOOST_ZZ3417/requirements.txt
    python XGBOOST_ZZ3417/train_xgboost.py --mode all --output XGBOOST_ZZ3417/aligned_results

The default input is the shared historical_mean panel URL. A local copy may be
used only when its SHA-256 matches the value documented above.
