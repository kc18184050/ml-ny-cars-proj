# Lasso on the team-hourly release

`Team_Hourly_Lasso.ipynb` contains the executed validation and test summary for the shared team comparison. The inputs are the 2023 and 2024 Parquet files and `manifest.json` from the [team-hourly release](https://github.com/kc18184050/ml-ny-cars-proj/releases/tag/team-hourly).

The model uses the manifest's `log_yellow_pickups` and `log_fhvhv_pickups` targets. It uses all 2,294,596 training rows from 2023 and evaluates on all 2,300,884 test rows from 2024 for each service and feature variant. The script verifies file hashes, years, row counts and zone-hour keys. It also checks both seasonal denominators and the test baseline on the 2,300,360 rows with a valid weekly prediction.

The own-service and both-services model variants use the same respective input columns as Random Forest. These include weather, lagged drop-offs, recent trip duration and nearby pickup demand. The revision compares raw count histories with two transformations on the same validation folds. `log_lags` applies `log1p` to the pickup lags, matching how the Linear Regression branch transforms those columns. `log_lags_and_means` also applies it to the 3-hour and 24-hour rolling pickup averages. The target and the other predictors retain their original definitions.

Five expanding-window folds validate from July through November 2023. For each service, the own-service validation MAE selects the transformation and alpha from the two log-transformed candidates. The raw-count variant uses the same grid as a control. The grid extends to `1e-8`, below the previous minimum of `3e-6`. `preprocessing_validation.csv` reports each variant's best alpha and whether it reached the grid's lower edge. The both-services fit reuses the same service's selected preprocessing and alpha. The full 2024 panel is held out for final evaluation.

Lasso one-hot encodes zone, hour and weekday, then median-imputes and standardizes the other columns using the current training split. The LARS solver fits the compact equivalent design, and each fit is checked against a dual feasible bound. Predictions are clipped at zero on the log scale.

`test_scores.csv` uses log MAE, log RMSE and weekly log MASE and includes counts-scale MAE. For each service, MASE uses the team manifest's 2023 weekly-naïve denominator. `comparison_with_rf.csv` places the four Lasso rows alongside the published RF rows on the same test panel. [Published RF scores](https://github.com/kc18184050/ml-ny-cars-proj/blob/8ae39a87e8fc5f051d9f3ddd373276c2541f34d3/random-forest/results/test_scores.csv)

`training_size.csv` reports both-services models trained on 3, 6 and 12 months with the same 2024 test rows. The wall times include preprocessing for the phase being measured. Peak RSS is the sampled process memory, and the design-matrix column reports storage of the transformed input blocks. Runtime and memory measurements depend on the machine and runtime.

## Reproduce

Install the dependencies from the `lasso` directory and point the script at the directory containing the three release files.

```sh
python -m pip install numpy pandas scipy pyarrow scikit-learn psutil matplotlib
python team_hourly.py --data-dir /path/to/team-hourly --output team_hourly_results
```

Use `Team_Hourly_Lasso.ipynb` from the same directory to read the bundled tables. Set `RUN_TRAINING = True` and select your local data folder to rerun from the notebook. When the output directory contains the bundled `comparison_with_rf.csv`, the script refreshes its Lasso rows using the newly computed scores.
