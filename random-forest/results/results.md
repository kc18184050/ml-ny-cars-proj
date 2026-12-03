# NYC taxi demand forecasting with random forests

The target is log(1 + hourly pickups) for each NYC taxi zone.
Models use 2023 training data and 2024 test data.

## Held-out results

| Target | Inputs | MAE (log) | RMSE (log) | Weekly MASE | MAE (pickups) |
|---|---|---:|---:|---:|---:|
| yellow | own_service | 0.2554 | 0.3744 | 1.0662 | 3.14 |
| yellow | both_services | 0.2517 | 0.3730 | 1.0507 | 3.13 |
| fhvhv | own_service | 0.1692 | 0.2490 | 0.7402 | 12.42 |
| fhvhv | both_services | 0.1694 | 0.2492 | 0.7413 | 12.44 |

## Cross-service features and busy hours

- For yellow, adding lagged data from the other service gives lower test MAE (combined minus own-service MAE = -0.0037).
- yellow, own_service, busy zone-hours: MAE = 0.1422 on the log scale (50,251 rows).
- yellow, both_services, busy zone-hours: MAE = 0.1425 on the log scale (50,251 rows).
- For fhvhv, adding lagged data from the other service gives higher test MAE (combined minus own-service MAE = +0.0002).
- fhvhv, own_service, busy zone-hours: MAE = 0.1199 on the log scale (112,223 rows).
- fhvhv, both_services, busy zone-hours: MAE = 0.1202 on the log scale (112,223 rows).

See test_groups.csv for borough, hour, and demand-level errors.
See training_size.csv for accuracy, fit time, prediction time, and memory by training size.
See definitions.csv for the training thresholds and the descriptive service correlation.
The correlation is contemporaneous and does not establish incremental forecast value.
