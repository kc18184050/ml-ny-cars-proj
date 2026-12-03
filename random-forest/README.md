# NYC Taxi Demand Forecasting

This project uses scikit-learn's `RandomForestRegressor` to predict `log(1 + hourly pickups)` for each NYC taxi zone. It forecasts yellow taxis and high-volume for-hire vehicles (HVFHV) separately.

## Data

Place these files in `~/Downloads/data`.

- Monthly Yellow Taxi and HVFHV Parquet files from December 2022 through December 2024.
- The extracted TLC `taxi_zones/` folder, with `taxi_zones.shp` and its companion files.
- `weather_asos.csv`, with hourly weather observations.

[NYC TLC data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [IEM weather data](https://mesonet.agron.iastate.edu/request/download.phtml?network=NY_ASOS)

## Run

From the project folder, use Python 3.10 or later.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -u taxi_rf.py --offline --data-dir "$HOME/Downloads/data"
```

## Evaluation

December 2022 provides pickup history. We train and validate in month order on 2023 data, then test on 2024 data. Each forecast uses recent pickups and drop-offs, nearby demand, calendar features, and prior weather. For each service, we compare using its own trip history with using both services' histories.

| 2024 test target | Trip history | MAE | RMSE | Weekly MASE |
|---|---|---:|---:|---:|
| Yellow taxi | Own service | 0.2554 | 0.3744 | 1.0662 |
| Yellow taxi | Both services | 0.2517 | 0.3730 | 1.0507 |
| HVFHV | Own service | 0.1692 | 0.2490 | 0.7402 |
| HVFHV | Both services | 0.1694 | 0.2492 | 0.7413 |

MAE and RMSE use the log scale. Weekly MASE scales MAE by the 2023 error of forecasting the same zone and hour using the previous week's pickup count.

## Results

- [Summary](results/results.md) and [full test scores](results/test_scores.csv)
- [Errors by borough, hour, demand level, and busy period](results/test_groups.csv)
- [Accuracy, run time, and memory for 3, 6, and 12 months of training data](results/training_size.csv)
- [Validation scores](results/validation.csv) and [thresholds and service correlation](results/definitions.csv)
