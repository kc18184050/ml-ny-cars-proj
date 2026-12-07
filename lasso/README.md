# IEOR 4525 NYC Taxi Demand Forecasting with Lasso

This model forecasts next-hour demand for Yellow Taxi and high-volume for-hire vehicles (HVFHV). The target is `log(1 + pickups)` per NYC taxi zone and hour.

## Reproduce the results

Run these commands from the `lasso` directory.

```sh
python -m pip install numpy pandas scipy pyarrow scikit-learn
python taxi_lasso.py --output results
```

The script loads the [shared hourly demand panel](https://github.com/kc18184050/ml-ny-cars-proj/blob/historical_mean/historical_mean/data/processed/hourly_demand_panel.parquet) by default. To run with a local copy, use `python taxi_lasso.py hourly_demand_panel.parquet --output results`.

## Evaluation

The inputs are one-hot encoded taxi zone, hour of day, and day of week, plus standardized log-demand lags at 1, 24, and 168 hours. Each target has two variants, one with its own lag history and one with lags from both services. Panel rows flagged as repeated daylight-saving hours are excluded. All variants use the same evaluation rows with complete lags for both services.

For each target, five expanding-window folds validate on July through November 2023. The mean validation MAE of the own-service variant selects `alpha`, which is then shared across that target's two variants. The final models are fitted on 2,249,008 eligible 2023 rows and evaluated on 2,299,312 eligible 2024 rows.

MAE and RMSE are on the log-demand scale. Weekly MASE divides test MAE by the 2023 MAE of a same-zone, same-hour forecast lagged by one week. The reported nonzero coefficient count excludes the intercept.

| Target | Lag history | Alpha | Lasso MAE | Lasso RMSE | Weekly MASE | Nonzero coefficients | Ridge MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Yellow Taxi | Yellow Taxi | 0.003 | 0.2674 | 0.4089 | 1.1160 | 4 | 0.2693 |
| Yellow Taxi | Both | 0.003 | 0.2678 | 0.4086 | 1.1175 | 5 | 0.2710 |
| HVFHV | HVFHV | 0.00003 | 0.1843 | 0.2690 | 0.8067 | 127 | 0.1843 |
| HVFHV | Both | 0.00003 | 0.1839 | 0.2682 | 0.8047 | 250 | 0.1839 |

For Yellow Taxi using its own history, Lasso reduced MAE by about 0.7% relative to Ridge, with a slightly higher RMSE. Adding the other service's history changed MAE by less than 0.0005 for either target. The Ridge values are the reported results from the [linear regression component](https://github.com/kc18184050/ml-ny-cars-proj/tree/Linear-Regression/linear_regression#2024-ridge-test-results).

## Result files

| File | Contents |
| --- | --- |
| `results/test_scores.csv` | Four final models, with accuracy, sparsity, elapsed time, and matrix size |
| `results/alpha_sweep.csv` | Mean validation metrics by target and `alpha` |
| `results/validation_folds.csv` | Metrics for every validation fold |
| `results/test_slices.csv` | Final errors by borough, hour, demand level, and busy status |
| `results/training_size.csv` | Accuracy and runtime for 3, 6, and 12 months of own-service training data |

Demand slices use actual outcomes and cutoffs estimated from 2023. Zero demand is a separate group. The median separates low and medium demand. High demand is above the 90th percentile, and busy periods are at or above the 95th percentile. Fit time includes training preprocessing, and prediction time includes test preprocessing. Training matrix MiB measures storage for the sparse encoded matrix.
