# Linear Regression Results

These tables come from the saved outputs in [Linear Regression.ipynb](../Linear%20Regression.ipynb). No models were rerun. Validation uses July–November 2023 and test results use 2024. MAE and RMSE are measured on the `log(1 + pickups)` scale.

The existing four-row [Ridge test scores](../test_scores.csv) stay next to the notebook. The files here provide the supporting results.

| File | What it shows |
| --- | --- |
| [test_ols_vs_ridge.csv](test_ols_vs_ridge.csv) | Own-service OLS and Ridge scores for Yellow Taxi and HVFHV, plus the saved HVFHV weekly naive results |
| [ridge_alpha_validation.csv](ridge_alpha_validation.csv) | Five-fold average scores for the Ridge settings tested for each target. Alpha 0 is the HVFHV OLS reference |
| [yellow_validation_summary.csv](yellow_validation_summary.csv) | Average validation MAE and RMSE for the Yellow Taxi lag and cross-service experiments |
| [yellow_validation_by_month.csv](yellow_validation_by_month.csv) | Validation MAE by month for those same experiments |
| [yellow_error_by_borough.csv](yellow_error_by_borough.csv) | Yellow Taxi test MAE by borough |
| [yellow_error_by_demand.csv](yellow_error_by_demand.csv) | Yellow Taxi test MAE for different observed pickup counts |
| [yellow_busy_period.csv](yellow_busy_period.csv) | Yellow Taxi test MAE for zone-hours with at least 204 pickups |
| [yellow_training_size.csv](yellow_training_size.csv) | Ridge scores and single-run fit and prediction times for three training windows. Timing includes encoding |
| [yellow_error_by_hour.png](yellow_error_by_hour.png) | Original hourly MAE plot from the notebook |
| [yellow_error_by_borough.png](yellow_error_by_borough.png) | Chart of the borough MAE table |

Compare validation scores within the same experiment. The lag experiments use slightly different sets of eligible records because they require different amounts of prior history.
