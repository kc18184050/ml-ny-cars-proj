# IEOR 4525 NYC Taxi Demand Forecasting with Lasso

This model forecasts next-hour demand for Yellow Taxi and high-volume for-hire vehicles (HVFHV). The target is `log(1 + pickups)` per NYC taxi zone and hour.

## Notebook and reproduction

Open `Lasso.ipynb` to view the executed analysis, tables, and figures. It can read the bundled results or rerun model fitting. Set `RUN_EXPERIMENTS = True` in the first code cell to refit the models. Run these commands from the `lasso` directory for a command-line run.

```sh
python -m pip install numpy pandas scipy pyarrow scikit-learn psutil matplotlib
python taxi_lasso.py --output results
```

The script loads `hourly_demand_panel.parquet` by default. To run with a local copy, use `python taxi_lasso.py hourly_demand_panel.parquet --output results`. The input used for the bundled run contains 4,596,004 rows and has SHA-256 `e2139c5a4acba61f86121a77a0dfacd5fe9c4f9bdfb99cc54656e1e698ff98b4`. [Shared hourly demand panel](https://github.com/kc18184050/ml-ny-cars-proj/blob/historical_mean/historical_mean/data/processed/hourly_demand_panel.parquet)

## Evaluation

The matched feature set uses one-hot encoded taxi zone, hour of day, and day of week, plus standardized log-demand lags at 1, 24, and 168 hours. The expanded feature set adds borough, cyclical month, observed US federal holidays, lags at 2 and 3 hours, the prior 24-hour mean, and the prior 6-hour mean minus the 24-hour mean. Rolling windows use hours before the target. Both services have an own-history variant and a pooled-history variant, with separate targets. Panel rows flagged as repeated daylight-saving hours are excluded. All variants use the same complete matched-lag cohort.

For each target and feature set, five expanding-window folds validate from July through November 2023. The mean validation MAE of the own-service variant selects `alpha`, which is then used for the two-service variant. Numeric imputation and scaling are fitted within each training period. Final models use 2,249,008 eligible 2023 rows and 2,299,312 eligible 2024 test rows.

MAE and RMSE are on the log-demand scale. Weekly MASE divides test MAE by the 2023 MAE of a same-zone, same-hour forecast lagged by one week. The reported nonzero coefficient count excludes the intercept. The table below uses the matched feature set for the comparison with Ridge.

| Target | Lag history | Alpha | Lasso MAE | Lasso RMSE | Weekly MASE | Nonzero coefficients | Ridge MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Yellow Taxi | Yellow Taxi | 0.003 | 0.2674 | 0.4089 | 1.1160 | 4 | 0.2693 |
| Yellow Taxi | Both | 0.003 | 0.2678 | 0.4086 | 1.1175 | 5 | 0.2710 |
| HVFHV | HVFHV | 0.00003 | 0.1843 | 0.2690 | 0.8067 | 127 | 0.1843 |
| HVFHV | Both | 0.00003 | 0.1839 | 0.2682 | 0.8047 | 250 | 0.1839 |

For Yellow Taxi using its own history, Lasso reduced MAE by about 0.7% relative to Ridge, with a slightly higher RMSE. Adding the other service's history changed matched-model MAE by less than 0.0005 for either target. [Published Ridge results](https://github.com/kc18184050/ml-ny-cars-proj/tree/Linear-Regression/linear_regression#2024-ridge-test-results)

On the same 2024 rows, the expanded inputs reduced Yellow Taxi own-history MAE from 0.2674 to 0.2662 and HVFHV two-service MAE from 0.1839 to 0.1825. Yellow Taxi two-service MAE rose from 0.2678 to 0.2698. This comparison helps identify which target and input combinations benefited from the additional features.

## Result files

| File | Contents |
| --- | --- |
| `results/test_scores.csv` | Four final models, with accuracy, sparsity, elapsed time, and matrix size |
| `results/alpha_sweep.csv` | Mean validation metrics by target and `alpha` |
| `results/validation_folds.csv` | Metrics for every validation fold |
| `results/test_slices.csv` | Final errors by borough, hour, demand level, and busy status |
| `results/training_size.csv` | Accuracy and runtime for 3, 6, and 12 months of own-service training data |
| `results/feature_set_comparison.csv` | Matched and expanded model scores on the same 2024 rows |
| `results/expanded_*.csv` | Validation folds, penalty sweep, and subgroup errors for expanded features |
| `results/seasonal_baseline.csv` | 2024 weekly-naive errors and 2023 MASE denominators |
| `results/coefficients.csv` | Fitted coefficients and intercepts for all eight models |
| `results/service_correlation.csv` | Pearson correlation of the two log-demand series in the 2023 training sample |

Demand slices use actual outcomes and cutoffs estimated from 2023. Zero demand is a separate group. The median separates low and medium demand. High demand is above the 90th percentile, and busy periods are at or above the 95th percentile. Fit time includes training preprocessing, and prediction time includes test preprocessing. Memory columns report sampled peak process RSS, its increase over the start of the phase, and sparse training matrix storage. Weather, nearby-zone demand, drop-offs, and travel duration require additional joins and are outside this model's feature sets.
