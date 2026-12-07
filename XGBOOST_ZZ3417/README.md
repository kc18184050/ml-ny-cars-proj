# XGBOOST_ZZ3417

This folder is the isolated XGBoost contribution for the NYC taxi-demand
project. It does not modify or depend on any teammate model folders.

## Task

The model forecasts log of one plus next-hour pickups by service type and taxi
zone. The forecast origin is the end of hour t, so completed pickup and
drop-off counts from hour t are valid inputs for predicting demand in hour
t plus one.

## Contents

- train_xgboost.py: chronological tuning and final-training script.
- xgboost_model_report.md: method, results, limitations, and grading review.
- results/: compact validation, holdout, tuning, feature-importance, and
  subgroup metric files.

The large model binary and prediction Parquet are intentionally not included.

## Required input

The script expects a cleaned model-ready Parquet file with the same columns
described in the report, including hour, service_type, zone_id, borough,
pickup_count, dropoff_count, lag features, and target_log_pickups_next_hour.

Pass its location explicitly with the input argument.

## Run

Install dependencies:

    python -m pip install -r XGBOOST_ZZ3417/requirements.txt

Run chronological hyperparameter selection:

    python XGBOOST_ZZ3417/train_xgboost.py --mode tune --input path/to/model_ready.parquet --output XGBOOST_ZZ3417/output --tuning-max-train-rows 100000 --n-estimators 350 --early-stopping-rounds 40 --n-jobs 8

Train the final model:

    python XGBOOST_ZZ3417/train_xgboost.py --mode final --input path/to/model_ready.parquet --output XGBOOST_ZZ3417/output --max-train-rows 1000000 --n-jobs 8

## Current January 2024 holdout

| Metric | Result |
|---|---:|
| Log-RMSE | 0.3237 |
| MAE | 1.2740 |
| RMSE | 5.9909 |
| MASE versus weekly seasonal baseline | 0.7242 |
| OOS R-squared versus weekly seasonal baseline | 0.5718 |

The baseline is aligned to the same forecast target hour in the prior week.
