# XGBOOST_ZZ3417 - team-hourly Release Model

This is the XGBoost component for the NYC taxi-demand project. It uses the
team's published team-hourly GitHub Release rather than an independently
prepared local panel.

## Data contract

- Release: team-hourly
- 2023 file: nyc_taxi_hourly_2023.parquet, used only for training and
  expanding-window validation
- 2024 file: nyc_taxi_hourly_2024.parquet, used only once for final testing
- Rows: 2,294,596 for 2023 and 2,300,884 for 2024
- Services: Yellow Taxi and HVFHV
- Key: local NYC hour and taxi zone

The committed selected configuration records the Release URLs and SHA-256
checksums. The model uses the release's prepared calendar, weather, spatial,
service-lag, nearby-demand, drop-off, and duration features.

## Validation design

For each service, three regularized XGBoost candidates are selected using five
expanding validation folds: July through November 2023. Every fold is trained
only on observations earlier than its validation month. The final model trains
on a deterministic 1.5 million-row sample from 2023 and evaluates the untouched
2024 file.

Metrics are log-demand MAE/RMSE, weekly-naive MASE, and OOS R-squared versus
the supplied 168-hour weekly-naive prediction.

## Final 2024 results

| Service | Log-MAE | Log-RMSE | MASE | OOS R-squared |
|---|---:|---:|---:|---:|
| Yellow Taxi | 0.2402 | 0.3653 | 0.8094 | 0.4839 |
| HVFHV | 0.1534 | 0.2268 | 0.6706 | 0.5808 |

The detailed model report is in xgboost_model_report.md. Result files are in
team_hourly_results/.

## Reproduction

The script defaults to the two team-hourly Release URLs:

    python -m pip install -r XGBOOST_ZZ3417/requirements.txt
    python XGBOOST_ZZ3417/train_xgboost.py --mode all --output XGBOOST_ZZ3417/team_hourly_results

Use local downloaded Parquet paths with --train and --test only after verifying
their SHA-256 values against team_hourly_results/selected_config.json.
