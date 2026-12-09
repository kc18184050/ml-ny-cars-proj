# XGBoost Report — Aligned Shared-Panel Experiment

## Data and task alignment

This revision uses the exact hourly-demand panel produced in the
historical_mean branch and consumed by the Linear Regression and Lasso
components. The Parquet file has SHA-256
e2139c5a4acba61f86121a77a0dfacd5fe9c4f9bdfb99cc54656e1e698ff98b4.

The source contains 4,596,004 NYC taxi-zone/hour records from January 2023
through December 2024. It covers only the two group services: Yellow Taxi and
High-Volume For-Hire Vehicles (HVFHV). The XGBoost preprocessing converts the
wide panel to 9,092,448 complete service-zone/hour modeling records after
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
Lasso components. Earlier XGBoost artifacts based on Green/FHV data or a
January-only 2024 holdout are retired and must not be compared with these
results.

## Model selection

Three compact XGBoost configurations were evaluated with a 100,000-row,
class-balanced training sample per fold.

| Candidate | Mean log-MAE | Mean log-RMSE | Mean OOS R-squared | Median trees |
|---|---:|---:|---:|---:|
| Shallow regularized | **0.1973** | **0.3047** | **0.4989** | 331 |
| Medium default | 0.1983 | 0.3093 | 0.4866 | 150 |
| Deeper regularized | 0.2020 | 0.3148 | 0.4691 | 142 |

The selected model uses depth 6, learning rate 0.07, minimum child weight 20,
subsample 0.90, column subsample 0.80, alpha 0.05, lambda 2.0, and 331 trees.

## Final 2024 test

The final fit uses a class-balanced one-million-row sample from the complete
2023 training set and evaluates 4,596,528 2024 service-zone/hour rows.

| Metric | XGBoost | Weekly seasonal baseline |
|---|---:|---:|
| Log-demand MAE | **0.2057** | 0.2627 |
| Log-demand RMSE | **0.3161** | 0.4365 |
| MASE | **0.7832** | 1.0000 |
| OOS R-squared | **0.4754** | 0.0000 |
| Pickup MAE | 7.5758 | 11.4640 |
| Pickup RMSE | 18.3919 | 29.7424 |

The model improves on the seasonal baseline by roughly 22% in log-demand MAE
and explains 47.5% of the baseline-relative out-of-sample squared error.

The three largest gain features are the 168-hour pickup lag (0.649), the
one-hour pickup lag (0.218), and the 24-hour pickup lag (0.123), which is
consistent with strong weekly, short-term, and daily demand patterns.

## Reproduction

Run from the repository root:

    python -m pip install -r XGBOOST_ZZ3417/requirements.txt
    python XGBOOST_ZZ3417/train_xgboost.py --mode all --output XGBOOST_ZZ3417/aligned_results

The default input is the shared historical_mean panel URL. A local copy may be
used only when its SHA-256 matches the value documented above.
