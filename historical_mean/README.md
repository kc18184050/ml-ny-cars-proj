# NYC Taxi Demand Forecasting — Historical Mean

## Project Overview

This notebook implements the Historical Mean baseline for the
IEOR 4525 NYC Taxi Demand Forecasting group project.

The objective is to forecast hourly pickup demand across NYC taxi
zones for two markets:

- Yellow Taxi
- High Volume For-Hire Vehicles (HVFHV)

## Data

- Source: NYC Taxi and Limousine Commission (TLC)
- Period: January 2023 to December 2024
- Raw files: 48 monthly Parquet files
- Raw data size: approximately 12.04 GB
- Number of taxi zones: 262
- Forecast target: log(1 + pickups)

Raw trip records and intermediate cleaned files are excluded
from the repository and can be regenerated using the notebook.

## Methodology

Three Historical Mean specifications are evaluated:

- HM1: Taxi zone
- HM2: Taxi zone and hour of day
- HM3: Taxi zone, day of week and hour of day

Model selection uses five expanding-window validation folds
during 2023. The final model is trained on the full 2023 dataset
and evaluated on the 2024 test dataset.

Evaluation metrics include MAE, RMSE and MASE.

## Environment Setup

Python version used: 3.11.14.

Install the required packages:

```bash
pip install -r requirements.txt
```

## Execution

1. Open historical_mean.ipynb in VS Code or Jupyter.
2. Select the configured Python environment.
3. Set the notebook working directory to this project folder.
4. Restart the kernel and run all cells.
5. Save the notebook after execution.

The notebook downloads missing raw data and regenerates the
processed datasets and experimental results.

A full execution requires internet access and sufficient
disk space for raw and intermediate data.

## Repository Structure

```text
historical_mean/
├── historical_mean.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── taxi_zone_lookup.csv
├── data/
│   └── processed/
│       └── hourly_demand_panel.parquet
└── results/
    ├── tables/
    ├── figures/
    └── predictions/
        └── historical_mean_predictions.parquet
```

## Outputs

- Data quality and cleaning summaries
- Exploratory data analysis
- Cross-validation results
- Out-of-sample evaluation metrics
- Seasonal naive benchmark comparison
- Spatial and temporal error analysis
- Demand-level and busy-period error analysis
- Training size and computational efficiency analysis
- Zone-hour demand predictions

## Data Processing Notes

- Unobserved zone-hour combinations are treated as zero recorded pickups.
- Merged autumn daylight saving time hours are excluded from
  model training and evaluation.
- Out-of-month records within the overall study period are retained.
- Forecasting accuracy is evaluated on the log-demand scale.

## Group Integration

This repository contains the current standalone Historical Mean
implementation. Shared data processing rules, evaluation definitions
and repository structure will be aligned during group integration.
