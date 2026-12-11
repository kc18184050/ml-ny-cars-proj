# NYC Taxi Demand Forecasting

IEOR 4525 group project. We forecast next-hour pickups, as log(1 + pickups), in each of New York City's 262 TLC taxi zones for two markets: **Yellow Taxi** and **high-volume for-hire vehicles (HVFHV)**, the TLC category for app-based services such as Uber and Lyft.

Five models of increasing complexity are compared on one shared dataset and one evaluation protocol.

## Repository layout

| Folder | Model | Start here |
|---|---|---|
| [`historical_mean/`](historical_mean/) | Historical mean baseline (zone × weekday × hour) and exploratory data analysis | [README](historical_mean/README.md) · [notebook](historical_mean/historical_mean.ipynb) |
| [`linear_regression/`](linear_regression/) | OLS and Ridge regression | [README](linear_regression/README.md) · [notebook](linear_regression/Linear%20Regression.ipynb) |
| [`lasso/`](lasso/) | Lasso regression | [TEAM_HOURLY.md](lasso/TEAM_HOURLY.md) · [notebook](lasso/Team_Hourly_Lasso.ipynb) |
| [`random-forest/`](random-forest/) | Random forest; also the pipeline that builds the shared dataset | [README](random-forest/README.md) · [`taxi_rf.py`](random-forest/taxi_rf.py) |
| [`XGBOOST_ZZ3417/`](XGBOOST_ZZ3417/) | XGBoost, including hyperparameter sweeps | [README](XGBOOST_ZZ3417/README.md) · [model report](XGBOOST_ZZ3417/xgboost_model_report.md) |

Each folder has its own `requirements.txt` or install instructions, code and result tables.

> **Lasso note:** `lasso/team_hourly.py` and `lasso/team_hourly_results/` hold the results on the shared dataset that are compared below. `lasso/README.md`, `lasso/Lasso.ipynb` and `lasso/results/` come from an earlier version of the panel and are kept for reference only.

## Data

All models use the shared **team-hourly** dataset, published as a [GitHub Release](https://github.com/kc18184050/ml-ny-cars-proj/releases/tag/team-hourly). It contains one row per taxi zone per local hour and was built once from the raw data by the random-forest pipeline.

| Split | Period | Zone-hours |
|---|---|---:|
| Training and validation | Jan to Dec 2023 | 2,294,596 |
| Test | Jan to Dec 2024 | 2,300,884 |

- **Sources:** [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) (December 2022 to December 2024; December 2022 supplies lag history only), the TLC taxi-zone shapefile, and hourly ASOS weather from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml?network=NY_ASOS).
- **Features:**
  - Zone and borough.
  - Hour, weekday, month and holidays.
  - Pickup lags at 1, 2, 3, 24 and 168 hours.
  - 3-hour and 24-hour rolling means, and a trend feature.
  - Pickups in nearby zones.
  - Recent drop-offs.
  - Recent trip duration, as a proxy for congestion.
  - Temperature, precipitation and a wet-weather flag.
- **No leakage:** every feature uses only information available before the hour being forecast.

## Evaluation protocol

- **Validation:** five expanding-window folds. Training starts in January 2023, and the validation months run from July to November 2023. Data is never shuffled.
- **Test:** the selected model is refitted on 2023 and evaluated once on all of 2024.
- **Metrics:** log MAE, log RMSE and weekly MASE. MASE divides the 2024 test MAE by the 2023 MAE of a same-zone, same-hour, one-week-earlier forecast: 0.2396 for Yellow and 0.2285 for HVFHV.
- **Also reported for every model:**
  - Errors by borough, hour of day, demand level and unusually busy periods.
  - Accuracy, time and memory with 3, 6 and 12 months of training data.
  - Own-market vs. both-markets history.

## Results (2024 test, log scale, lower is better)

| Model | Yellow MAE | Yellow RMSE | HVFHV MAE | HVFHV RMSE |
|---|---:|---:|---:|---:|
| Weekly naive (reference) | 0.2968 | 0.5085 | 0.2287 | 0.3503 |
| Historical mean | 0.2707 | 0.4284 | 0.1917 | 0.2828 |
| OLS (own market) | 0.2711 | 0.3979 | 0.1820 | 0.2635 |
| Ridge (own market) | 0.2713 | 0.3994 | 0.1820 | 0.2635 |
| Lasso (both markets) | 0.2656 | 0.3950 | 0.1802 | 0.2622 |
| Random forest (both markets) | 0.2517 | 0.3730 | 0.1694 | 0.2492 |
| **XGBoost (both markets)** | **0.2402** | **0.3653** | **0.1534** | **0.2268** |

- **XGBoost is the most accurate model in both markets.** Its log MAE is 11% (Yellow) and 20% (HVFHV) below the historical mean.
- **The other market's history adds little.** It changes test MAE by less than 1.5% for every model.
- **Three months of training data is nearly as accurate as twelve** for every model tested.

Full tables are in each model's results folder and in the group report.

## Reproducing

Each model runs on its own; see its README for exact commands. Most scripts download and checksum-verify the team-hourly Release files, or read them from a local folder. To rebuild the dataset from raw TLC data, run `random-forest/taxi_rf.py` as described in [its README](random-forest/README.md).

## Branches

Each model was developed on its own branch (`historical_mean`, `Linear-Regression`, `Lasso`, `XGBOOST_ZZ3417`) and merged into `main`. `main` contains the final version of every model.
