# Lasso on the team-hourly release

`Team_Hourly_Lasso.ipynb` contains the executed validation and test summary for the shared team comparison. The inputs are the 2023 and 2024 Parquet files and `manifest.json` from the [team-hourly release](https://github.com/kc18184050/ml-ny-cars-proj/releases/tag/team-hourly).

The model uses the manifest's `log_yellow_pickups` and `log_fhvhv_pickups` targets. It uses all 2,294,596 training rows from 2023 and evaluates on all 2,300,884 test rows from 2024 for each service and feature variant. The script verifies file hashes, years, row counts and zone-hour keys. It also checks both seasonal denominators and the test baseline on the 2,300,360 rows with a valid weekly prediction.

The own-service and both-services model variants use the same respective raw feature columns as Random Forest. These include weather, lagged drop-offs, recent trip duration and nearby pickup demand. Lasso one-hot encodes zone, hour and weekday, then median-imputes and standardizes the other columns using the current training split. The LARS solver fits Lasso on the compact equivalent design, and each fit is checked against a dual feasible bound. Predictions are clipped at zero on the log scale. Five expanding-window folds validate from July through November 2023. For each service, mean validation MAE selects the alpha on its own-service design, and the both-services variant reuses that alpha.

`test_scores.csv` uses log MAE, log RMSE and weekly log MASE and includes counts-scale MAE. For each service, MASE uses the team manifest's 2023 weekly-naïve denominator. `comparison_with_rf.csv` places the four Lasso rows alongside the published RF rows on the same test panel. [Published RF scores](https://github.com/kc18184050/ml-ny-cars-proj/blob/8ae39a87e8fc5f051d9f3ddd373276c2541f34d3/random-forest/results/test_scores.csv)

`training_size.csv` reports both-services models trained on 3, 6 and 12 months with the same 2024 test rows. The wall times include preprocessing for the phase being measured. Peak RSS is the sampled process memory, and the design-matrix column reports storage of the transformed input blocks. Runtime and memory measurements depend on the machine and runtime.

## Reproduce

Install the dependencies from the `lasso` directory and point the script at the directory containing the three release files.

```sh
python -m pip install numpy pandas scipy pyarrow scikit-learn psutil matplotlib
python team_hourly.py --data-dir /path/to/team-hourly --output team_hourly_results
```

Use `Team_Hourly_Lasso.ipynb` from the same directory to read the bundled tables. Set `RUN_TRAINING = True` and select your local data folder to rerun from the notebook.
