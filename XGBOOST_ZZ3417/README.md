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

For each service, three regularized XGBoost candidates are compared on five
expanding validation folds (July through November 2023). Each fold uses
training hours before its validation month. The selected both-services
settings are reused for the own-history check on the same folds.

The two feature variants share calendar, weather and location features.
Own-history uses the target service's demand history. Both-services also
uses the other service's demand history. Within each service, the final fits
use the same hyperparameters, tree count and reproducible 1.5 million-row
sample of 2023. They score all 2,300,884 rows of the 2024 file.

Final MASE divides 2024 log-MAE by the fixed 2023 weekly-naive log-MAE in the
team-hourly manifest (Yellow: 0.2395944; HVFHV: 0.2285211). The 2024
weekly-naive MAE and baseline-relative OOS R-squared describe performance
against the observed 2024 benchmark.

## Final 2024 results

| Service | History | Log-MAE | Log-RMSE | Team MASE | OOS R-squared |
|---|---|---:|---:|---:|---:|
| Yellow Taxi | Own service | 0.240770 | 0.365938 | 1.004905 | 0.482046 |
| Yellow Taxi | Both services | 0.240211 | 0.365276 | 1.002575 | 0.483919 |
| HVFHV | Own service | 0.153495 | 0.226842 | 0.671690 | 0.580657 |
| HVFHV | Both services | 0.153383 | 0.226808 | 0.671197 | 0.580783 |

Adding the other service's history lowers 2024 log-MAE by 0.23% for
Yellow and 0.07% for HVFHV under the fixed model settings.

See the [model report](xgboost_model_report.md) and
[result files](team_hourly_results/).

## Reproduction

The script defaults to the two team-hourly Release URLs:

    python -m pip install -r XGBOOST_ZZ3417/requirements.txt
    python XGBOOST_ZZ3417/train_xgboost.py --mode all --output XGBOOST_ZZ3417/team_hourly_results

Use --mode final to reproduce the four final fits from the committed
configuration. Use --mode validate-history to rerun the own-history
validation checks from that configuration.

## Project diagnostics

Run from the repository root with the committed 2023 configuration:

    python XGBOOST_ZZ3417/run_diagnostics.py --experiment benchmark
    python XGBOOST_ZZ3417/run_diagnostics.py --experiment sweep

The benchmark scores the same 2024 test cohort for each training window.
It produces the 3-, 6-, and 12-month accuracy, timing and process-memory
table, plus the full-year error breakdowns for both history variants.
The sweep varies one parameter at a time on the November 2023 validation
fold. Use the original training script to reproduce the published tuning
and final-test tables.

Use local downloaded Parquet paths with --train and --test only after verifying
their SHA-256 values against team_hourly_results/selected_config.json.
