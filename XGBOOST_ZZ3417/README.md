# XGBOOST_ZZ3417 — Shared-Data XGBoost Model

This is the XGBoost contribution to the NYC taxi-demand project. It is aligned
to the data, target, services, time splits, and evaluation protocol used by the
Historical Mean, Linear Regression, and Lasso components.

## Shared data contract

The input is exactly the processed hourly panel committed by the
historical_mean branch:

- source: NYC TLC Yellow Taxi and High-Volume For-Hire Vehicle data;
- shared file: historical_mean/data/processed/hourly_demand_panel.parquet;
- file SHA-256: e2139c5a4acba61f86121a77a0dfacd5fe9c4f9bdfb99cc54656e1e698ff98b4;
- source rows: 4,596,004 zone-hour records, January 2023 through December 2024;
- services: Yellow Taxi and HVFHV only.

The script converts the shared wide panel to a two-service modeling table. It
creates the same next-hour pickup task for each service, using current-hour
pickups and strictly historical 1, 2, 3, 24, and 168-hour lags. It excludes
the daylight-saving repeated hour, as do the Lasso and Ridge workflows.

## Evaluation

- Expanding validation folds: July through November 2023, trained only on
  prior observations.
- Final evaluation: all of 2024, after training only on 2023.
- Target: log(1 + next-hour pickups).
- Baseline: same service, same zone, same target hour one week earlier.

This replaces the earlier incompatible setup that used Green/FHV records and
only a January 2024 holdout. The committed aligned_results/ artifacts are the
authoritative XGBoost results for this branch.

## Run

The default input is the shared panel URL. A local copy of that exact file can
also be supplied with the input option.

    python -m pip install -r XGBOOST_ZZ3417/requirements.txt
    python XGBOOST_ZZ3417/train_xgboost.py --mode tune --output XGBOOST_ZZ3417/output
    python XGBOOST_ZZ3417/train_xgboost.py --mode final --output XGBOOST_ZZ3417/output

Use --mode all to run tuning and final evaluation together. Output artifacts
include fold metrics, tuning results, a selected configuration, full-2024 test
metrics, and feature importance. Predictions are written only when
--write-predictions is passed.
