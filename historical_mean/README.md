# Historical Mean — NYC Taxi Demand Forecasting

**IEOR 4525 — Machine Learning**

## 1. Project Overview

This notebook implements the Historical Mean baseline for the NYC
Taxi-Demand Forecasting and Vehicle Repositioning project.

The objective is to predict hourly pickup demand for two taxi markets:

- Yellow Taxi
- High-Volume For-Hire Vehicles (HVFHV)

Historical Mean serves as a transparent and computationally efficient
baseline against which more complex forecasting models can be evaluated,
including Linear Regression, Lasso, Random Forest and XGBoost.

The implementation uses the shared team dataset and evaluation protocol
to support consistent cross-model comparisons.

## 2. Data

The notebook uses the standardized hourly dataset provided through
the team's GitHub release:

https://github.com/kc18184050/ml-ny-cars-proj/releases/tag/team-hourly

### Required Data Files

Download the following files and place them in `data/team/`:

- `nyc_taxi_hourly_2023.parquet`
- `nyc_taxi_hourly_2024.parquet`
- `manifest.json`

The `taxi_zone_lookup.csv` file should be placed in the project root.

### Dataset Summary

| Dataset | Period | Zones | Zone-Hour Observations |
|---|---|---:|---:|
| Training | January–December 2023 | 262 | 2,294,596 |
| Test | January–December 2024 | 262 | 2,300,884 |
| Total | 2023–2024 | 262 | 4,595,480 |

The shared dataset contains pickup demand, calendar variables,
geographical information, weather conditions and historical
demand-related features.

The notebook preserves the original shared dataset, including its
observations, feature definitions and target variables.

File integrity, dataset structure and observation coverage are
validated before modelling.

Raw TLC trip records are not required to reproduce this notebook.

## 3. Model Specifications

The prediction target is log-transformed hourly pickup demand:

    y = log(1 + pickups)

Three Historical Mean specifications are evaluated:

| Model | Grouping Variables |
|---|---|
| HM1 | Zone |
| HM2 | Zone, Hour |
| HM3 | Zone, Weekday, Hour |

Predictions are calculated using historical group means estimated
exclusively from the corresponding training period.

A hierarchical fallback mechanism is implemented for unseen groups:

    HM3 → HM2 → HM1 → Global Mean

The model intentionally uses only geographical and calendar grouping
variables to provide a simple and interpretable forecasting baseline.

Dynamic demand, weather, drop-off and other-service features are not
included in the Historical Mean specifications.

## 4. Evaluation Protocol

### Time-Series Cross-Validation

Five expanding-window validation folds are used for model selection.

| Fold | Training Period | Validation Period |
|---|---|---|
| 1 | January–June 2023 | July 2023 |
| 2 | January–July 2023 | August 2023 |
| 3 | January–August 2023 | September 2023 |
| 4 | January–September 2023 | October 2023 |
| 5 | January–October 2023 | November 2023 |

The preferred specification is selected separately for each market
based on mean validation MAE.

HM3 is selected for both Yellow Taxi and HVFHV.

### Final Out-of-Sample Evaluation

The selected models are trained using the complete 2023 dataset
and evaluated on the complete 2024 dataset.

The evaluation metrics include:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Scaled Error (MASE)
- Mean Prediction Bias

All primary accuracy metrics are calculated on the log-demand scale.

MASE uses the shared market-specific 2023 weekly seasonal naive
scaling denominators.

A separate comparison against the actual 2024 weekly seasonal naive
forecasts is conducted using matched observations.

## 5. Detailed Error Analysis

Forecasting performance is examined across:

- Boroughs
- Hours of day
- Demand levels
- Unusually busy periods

Demand classifications are based on positive pickup counts in the
2023 training dataset, using quantiles of 1/3, 2/3 and 0.95 with
the higher interpolation method.

### Demand Classification Thresholds

| Market | Zero | Low | Medium | High | Unusually Busy |
|---|---:|---:|---:|---:|---:|
| Yellow Taxi | 0 | 1–2 | 3–27 | ≥28 | ≥204 |
| HVFHV | 0 | 1–40 | 41–112 | ≥113 | ≥319 |

Unusually busy observations are classified separately from the
four demand-level categories.

All thresholds are estimated exclusively from training data.

Observed test demand is used only for retrospective error analysis
and is not used as a forecasting input.

## 6. Training Size and Computational Efficiency

The selected Historical Mean specifications are evaluated using
three training windows ending in December 2023.

| Training Window | Period | Observations |
|---|---|---:|
| 3 months | October–December 2023 | 578,234 |
| 6 months | July–December 2023 | 1,156,730 |
| 12 months | January–December 2023 | 2,294,596 |

All experiments use the same complete 2024 test dataset and fixed
market-specific MASE scaling denominators.

Computational efficiency is evaluated using:

- Training time
- Prediction time
- Training peak RSS
- Prediction peak RSS
- Training extra RSS
- Prediction extra RSS

Training and prediction are repeated five times, with median
measurements reported.

RSS is measured using `psutil` and represents process-level
resident memory rather than isolated model storage.

Runtime and memory measurements may vary across execution
environments and repeated notebook runs.

## 7. Main Results

### Final 2024 Out-of-Sample Performance

| Market | Model | MAE | RMSE | MASE | Bias |
|---|---|---:|---:|---:|---:|
| Yellow Taxi | HM3 | 0.2707 | 0.4284 | 1.1300 | -0.1122 |
| HVFHV | HM3 | 0.1917 | 0.2828 | 0.8390 | -0.0431 |

Key findings:

- HM3 provides the strongest Historical Mean specification for
  both markets.

- Historical Mean outperforms the actual 2024 weekly seasonal
  naive forecast in overall matched-sample MAE and RMSE for
  both markets.

- HVFHV exhibits lower overall forecasting errors than Yellow Taxi.

- Forecasting performance varies across boroughs, hours and
  observed demand levels.

- Both markets exhibit stronger average underprediction during
  unusually busy observations.

- Historical Mean provides computationally efficient forecasts,
  with limited accuracy improvements from longer training windows.

The main limitations are the inability to respond directly to
changing demand conditions, unexpected demand shocks and dynamic
explanatory variables.

Back-transformation from log demand may also contribute to
underprediction on the pickup-count scale.

## 8. Notebook Structure

| Section | Description |
|---|---|
| 1 | Environment and Project Configuration |
| 2 | Shared Data Loading and Validation |
| 3 | Exploratory Data Analysis |
| 4 | Historical Mean Model |
| 5 | Detailed Error Analysis |
| 6 | Training Size and Computational Efficiency |
| 7 | Conclusion and Limitations |

## 9. Project Structure

```text
historical_mean/
├── historical_mean.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── taxi_zone_lookup.csv
│
├── data/
│   └── team/
│       ├── nyc_taxi_hourly_2023.parquet
│       ├── nyc_taxi_hourly_2024.parquet
│       └── manifest.json
│
└── results/
    ├── figures/
    ├── tables/
    └── predictions/
```

The shared dataset is downloaded separately and does not need
to be committed to the Git repository.

Output directories are created automatically when the notebook
is executed.

## 10. Reproduction Instructions

### Step 1 — Create a Python Environment

Python 3.11 is recommended.

```bash
conda create -n ieor4525 python=3.11 -y
conda activate ieor4525
```

### Step 2 — Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The main dependencies include:

- NumPy
- pandas
- PyArrow
- Matplotlib
- scikit-learn
- psutil
- Jupyter / IPython kernel

### Step 3 — Download the Shared Dataset

Download the required Parquet files and manifest from the
`team-hourly` GitHub release.

Place them in:

```text
data/team/
```

Ensure that `taxi_zone_lookup.csv` is available in the project root.

### Step 4 — Run the Notebook

Open `historical_mean.ipynb` in VS Code or Jupyter Notebook.

Select the configured Python environment and run all cells
sequentially from the project root.

The notebook automatically validates the shared data, estimates
the models, evaluates forecasts and exports the results.

## 11. Generated Outputs

### Tables

The `results/tables/` directory contains:

- Data quality and geographical validation summaries
- Exploratory demand statistics
- Temporal and spatial demand summaries
- Cross-market correlation results
- Cross-validation results
- Final out-of-sample performance metrics
- Seasonal naive comparisons
- Demand classification thresholds
- Detailed subgroup error metrics
- Training size and computational efficiency results

### Figures

The `results/figures/` directory contains:

- Demand distributions
- Hourly, weekly and monthly demand patterns
- Temporal autocorrelation
- Spatial demand concentration
- Actual versus predicted demand
- Borough and hourly forecast errors
- Demand-level and busy-period forecast errors
- Training size and computational performance

### Predictions

The `results/predictions/` directory contains the final 2024
out-of-sample Historical Mean predictions for both markets.

These predictions support subsequent cross-model comparisons
and potential vehicle repositioning analysis.

## 12. Reproducibility and Limitations

Historical Mean is deterministic given identical training data,
grouping variables and evaluation observations.

Forecast accuracy should therefore remain consistent across
repeated executions using the same dataset and software
configuration, subject to numerical precision.

Runtime and process-level memory measurements may vary due to
hardware, operating system scheduling, memory allocation and
RSS sampling limitations.

The training-size experiment measures the combined effects of
sample size and historical seasonal coverage.

The Historical Mean implementation provides a calendar-based
baseline rather than a feature-matched comparison with all
more complex forecasting models.