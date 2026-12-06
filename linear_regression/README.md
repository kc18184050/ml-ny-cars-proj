# Linear Regression for NYC Taxi Demand Forecasting

This part of the project tests how well linear regression predicts taxi demand one hour ahead. The goal is to predict how many pickups will happen in each NYC taxi zone in the next hour. Yellow Taxi and high-volume for-hire vehicles (HVFHV) are modeled separately.

## Data and features

The notebook uses the [processed hourly demand panel](https://github.com/kc18184050/ml-ny-cars-proj/blob/historical_mean/historical_mean/data/processed/hourly_demand_panel.parquet) from the `historical_mean` branch. Each row represents one taxi zone and one hour. The target is `log(1 + pickups)`.

The basic model uses taxi zone, hour of day, and day of week. These variables are one-hot encoded so the model treats them as categories. For example, zone 200 is a district ID, not a number that is twice as large as zone 100 in any meaningful way.

The lag models also use pickup demand from the previous hour, the same hour yesterday, and the same hour last week. These are called `lag_1`, `lag_24`, and `lag_168`. Only pickup counts from earlier hours are used as inputs. The pickup count for the hour being predicted is never included as a feature.

## Models and evaluation

The notebook compares ordinary least squares (OLS) and Ridge regression. Ridge works like ordinary linear regression but adds a penalty for large coefficients. The parameter `alpha` controls how strong that penalty is.

- **Training and validation** use 2023 data. Five expanding-window folds validate on July through November. For example, the first fold trains on January through June and validates on July.
- **Final testing** uses 2024 data. Models being compared are scored on the same zone-hour records with the required lag values.
- **Model selection** uses mean validation MAE. For the own-service Ridge models, this selected `alpha = 10000` for Yellow Taxi and `alpha = 1000` for HVFHV. Each value was kept fixed when adding the other service's history.

MAE and RMSE are measured on the log-demand scale, so they do not represent the number of pickups missed. RMSE gives more weight to large errors. Weekly MASE divides the 2024 model MAE by the error of the weekly naive forecast in 2023. The weekly naive forecast uses the observed demand from the same zone and hour one week earlier.

## 2024 Ridge test results

| Target | Pickup history used | MAE | RMSE | Weekly MASE |
| --- | --- | ---: | ---: | ---: |
| Yellow Taxi | Yellow Taxi only | 0.2693 | 0.4070 | 1.1242 |
| Yellow Taxi | Yellow Taxi and HVFHV | 0.2710 | 0.4060 | 1.1310 |
| HVFHV | HVFHV only | 0.1843 | 0.2688 | 0.8067 |
| HVFHV | Yellow Taxi and HVFHV | 0.1839 | 0.2679 | 0.8045 |

## What we found

- **Past demand helped the most.** Adding the previous-hour lag lowered average Yellow Taxi validation MAE from 0.4188 to 0.2809. In a separate comparison using matching records, adding the daily and weekly lags lowered MAE further, from 0.2811 to 0.2332.
- **Ridge made a small difference overall.** With three Yellow Taxi lags, Ridge lowered test MAE from 0.2712 to 0.2693 compared with OLS, but RMSE increased slightly. For HVFHV, OLS and Ridge both had a test MAE of 0.1843 when rounded to four decimal places.
- **Ridge helped more during unusually busy hours.** For Yellow Taxi records with at least 204 pickups in a zone-hour, Ridge had an MAE of 0.1811 compared with 0.2040 for OLS. On records with zero pickups, the weekly naive forecast did better than both models.
- **More training data did not clearly improve accuracy.** For Yellow Taxi Ridge, using the last 3, 6, or 12 months of 2023 gave test MAEs of 0.2689, 0.2704, and 0.2693. The 12-month model took longer to train, but the errors were very close.
- **The other service's history added little.** It slightly increased Yellow Taxi MAE and slightly reduced HVFHV MAE. The biggest improvement came from using each service's own past demand.

These results use the Historical Mean panel and a different set of features from the Random Forest model. Differences between their scores cannot be attributed to the model type alone.

## How to run

1. Install the packages.

   ```bash
   python -m pip install jupyter pandas numpy pyarrow scikit-learn matplotlib
   ```

2. Open [Linear Regression.ipynb](Linear%20Regression.ipynb) in Jupyter and run the cells in order. The first cell loads the processed Parquet file from GitHub, so it needs an internet connection. No separate raw data download is required.
3. See [test_scores.csv](test_scores.csv) for the four Ridge test results.
