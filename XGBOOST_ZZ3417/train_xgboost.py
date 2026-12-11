"""Train team-hourly XGBoost taxi-demand models with strict 2023/2024 splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


RELEASE = "https://github.com/kc18184050/ml-ny-cars-proj/releases/download/team-hourly"
TRAIN_URL = f"{RELEASE}/nyc_taxi_hourly_2023.parquet"
TEST_URL = f"{RELEASE}/nyc_taxi_hourly_2024.parquet"
# Fixed log-scale weekly-naive MAE from the team-hourly manifest.
TEAM_MASE_SCALE = {"yellow": 0.23959439992904663, "hvfhv": 0.22852106392383575}
# Both the weekly-naive prediction and its target must be in the training period.
MASE_TRAIN_START = "2023-01-08"
DATA_SHA256 = {
    "2023": "79ebf26539407f6c2b04ac672056f68b5cdb91fa39e99fd0733dc741eb0acb61",
    "2024": "435fe3476b35ebdf3dc6e0a304d6b60d3b5c63779923ba54b9cab98babc672a1",
}
SERVICES = {
    "yellow": {
        "target": "log_yellow_pickups",
        "baseline": "weekly_naive_log_yellow_pickups",
        "count": "yellow_pickups",
    },
    "hvfhv": {
        "target": "log_fhvhv_pickups",
        "baseline": "weekly_naive_log_fhvhv_pickups",
        "count": "fhvhv_pickups",
    },
}
SHARED_FEATURES = [
    "hour", "weekday", "month", "holiday", "temperature_f", "precipitation_in",
    "wet_last_hour", "zone", "longitude", "latitude", "Bronx", "Brooklyn",
    "Manhattan", "Queens", "Staten_Island",
]
SERVICE_FEATURES = {
    "yellow": [
        "yellow_pickup_lag_1", "yellow_pickup_lag_2", "yellow_pickup_lag_3",
        "yellow_pickup_lag_24", "yellow_pickup_lag_168", "yellow_mean_3h",
        "yellow_mean_24h", "yellow_trend_1_vs_24h",
        "yellow_nearby_pickups_1h", "yellow_dropoffs_1h", "yellow_duration_3h",
    ],
    "hvfhv": [
        "fhvhv_pickup_lag_1", "fhvhv_pickup_lag_2", "fhvhv_pickup_lag_3",
        "fhvhv_pickup_lag_24", "fhvhv_pickup_lag_168", "fhvhv_mean_3h",
        "fhvhv_mean_24h", "fhvhv_trend_1_vs_24h",
        "fhvhv_nearby_pickups_1h", "fhvhv_dropoffs_1h", "fhvhv_duration_3h",
    ],
}
NUMERIC_FEATURES = SHARED_FEATURES + SERVICE_FEATURES["yellow"] + SERVICE_FEATURES["hvfhv"]
FEATURES = NUMERIC_FEATURES + ["zone_id"]
HISTORY_VARIANTS = ("both-services", "own-history")
FOLDS = [
    ("2023-07", "2023-07-01", "2023-08-01"),
    ("2023-08", "2023-08-01", "2023-09-01"),
    ("2023-09", "2023-09-01", "2023-10-01"),
    ("2023-10", "2023-10-01", "2023-11-01"),
    ("2023-11", "2023-11-01", "2023-12-01"),
]
CANDIDATES = [
    {
        "name": "shallow_regularized",
        "learning_rate": 0.07,
        "max_depth": 6,
        "min_child_weight": 20.0,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.05,
        "reg_lambda": 2.0,
    },
    {
        "name": "medium",
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 12.0,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.02,
        "reg_lambda": 1.5,
    },
    {
        "name": "deep_regularized",
        "learning_rate": 0.04,
        "max_depth": 10,
        "min_child_weight": 25.0,
        "subsample": 0.8,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.08,
        "reg_lambda": 2.5,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=TRAIN_URL, help="team-hourly 2023 Parquet path or URL")
    parser.add_argument("--test", default=TEST_URL, help="team-hourly 2024 Parquet path or URL")
    parser.add_argument("--output", type=Path, default=Path("XGBOOST_ZZ3417/team_hourly_results"))
    parser.add_argument("--mode", choices=("tune", "validate-history", "final", "all"), default="all")
    parser.add_argument("--max-train-rows", type=int, default=1_500_000)
    parser.add_argument("--tuning-max-train-rows", type=int, default=200_000)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--n-jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=4525)
    parser.add_argument("--write-predictions", action="store_true")
    return parser.parse_args()


def fingerprint(path_or_url: str) -> str | None:
    path = Path(path_or_url)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_frame(path_or_url: str, year: int) -> pd.DataFrame:
    data = pd.read_parquet(path_or_url)
    expected = set(FEATURES + ["datetime"] + [item["target"] for item in SERVICES.values()] + [item["baseline"] for item in SERVICES.values()])
    missing = expected.difference(data.columns)
    if missing:
        raise ValueError(f"team-hourly {year} is missing columns: {sorted(missing)}")
    data["datetime"] = pd.to_datetime(data["datetime"])
    if not data["datetime"].dt.year.eq(year).all():
        raise ValueError(f"Expected only {year} timestamps.")
    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce").astype("float32")
    return data.sort_values(["datetime", "zone_id"]).reset_index(drop=True)


def feature_columns(service: str, history: str) -> list[str]:
    if history == "own-history":
        return SHARED_FEATURES + SERVICE_FEATURES[service] + ["zone_id"]
    return FEATURES


def feature_frame(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    frame = data[columns[:-1]].copy()
    frame["zone_id"] = pd.Categorical(data["zone_id"].astype("int16"), categories=sorted(data["zone_id"].unique()))
    return frame


def sample_rows(data: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if len(data) <= limit:
        return data
    return data.sample(n=limit, random_state=seed).sort_values("datetime").reset_index(drop=True)


def make_model(params: dict[str, object], args: argparse.Namespace, trees: int, early_stop: int | None) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        enable_categorical=True,
        n_estimators=trees,
        n_jobs=args.n_jobs,
        random_state=args.seed,
        early_stopping_rounds=early_stop,
        **{name: value for name, value in params.items() if name != "name"},
    )


def score(
    prediction: np.ndarray, evaluation: pd.DataFrame, service: str, mase_scale: float
) -> dict[str, float]:
    spec = SERVICES[service]
    actual = evaluation[spec["target"]].to_numpy(dtype="float32")
    baseline = evaluation[spec["baseline"]].to_numpy(dtype="float32")
    valid = np.isfinite(baseline)
    squared_error = np.square(actual[valid] - prediction[valid])
    baseline_error = np.square(actual[valid] - baseline[valid])
    mae = float(np.mean(np.abs(actual - prediction)))
    return {
        "mae_log": mae,
        "rmse_log": float(np.sqrt(np.mean(np.square(actual - prediction)))),
        "weekly_naive_mae_log": float(np.mean(np.abs(actual[valid] - baseline[valid]))),
        "mase_vs_weekly": mae / mase_scale,
        "mase_denominator_log": mase_scale,
        "oos_r2_vs_weekly": float(1 - squared_error.sum() / baseline_error.sum()),
        "evaluated_rows": int(len(evaluation)),
        "weekly_available_rows": int(valid.sum()),
    }


def fit_fold(
    train: pd.DataFrame, valid: pd.DataFrame, service: str, params: dict[str, object],
    args: argparse.Namespace, limit: int, history: str = "both-services",
) -> tuple[dict[str, float], int]:
    sampled = sample_rows(train, limit, args.seed)
    fitted = make_model(params, args, args.n_estimators, args.early_stopping_rounds)
    started = time.perf_counter()
    target = SERVICES[service]["target"]
    columns = feature_columns(service, history)
    validation_features = feature_frame(valid, columns)
    fitted.fit(
        feature_frame(sampled, columns),
        sampled[target],
        eval_set=[(validation_features, valid[target])],
        verbose=False,
    )
    prediction = fitted.predict(validation_features)
    # Validation can only estimate the scale using hours before the fold.
    baseline = train[SERVICES[service]["baseline"]]
    scale_rows = train["datetime"] >= MASE_TRAIN_START
    training_scale = float((train[target] - baseline).loc[scale_rows].abs().mean())
    metrics = score(prediction, valid, service, training_scale)
    rounds = int(getattr(fitted, "best_iteration", args.n_estimators - 1)) + 1
    metrics.update(train_rows=int(len(train)), sampled_train_rows=int(len(sampled)), validation_rows=int(len(valid)), boosted_rounds=rounds, fit_seconds=round(time.perf_counter() - started, 2))
    return metrics, rounds


def tune(train_data: pd.DataFrame, args: argparse.Namespace) -> tuple[dict[str, dict[str, object]], pd.DataFrame]:
    records: list[dict[str, object]] = []
    selected: dict[str, dict[str, object]] = {}
    for service in SERVICES:
        for candidate in CANDIDATES:
            for fold, start, end in FOLDS:
                training = train_data.loc[train_data["datetime"] < start]
                validation = train_data.loc[train_data["datetime"].between(start, end, inclusive="left")]
                metrics, _ = fit_fold(training, validation, service, candidate, args, args.tuning_max_train_rows)
                records.append({"service": service, "candidate": candidate["name"], "fold": fold, **metrics})
                print(
                    f"{service} {candidate['name']} {fold}: "
                    f"RMSE={metrics['rmse_log']:.4f}; MAE={metrics['mae_log']:.4f}",
                    flush=True,
                )
    folds = pd.DataFrame(records)
    for service in SERVICES:
        summary = folds.loc[folds["service"].eq(service)].groupby("candidate", as_index=False).agg(
            mean_mae_log=("mae_log", "mean"),
            mean_rmse_log=("rmse_log", "mean"),
            mean_oos_r2=("oos_r2_vs_weekly", "mean"),
            median_boosted_rounds=("boosted_rounds", "median"),
        ).sort_values(["mean_rmse_log", "mean_mae_log"])
        best_name = summary.iloc[0]["candidate"]
        best = next(item for item in CANDIDATES if item["name"] == best_name)
        selected[service] = {**best, "n_estimators": int(summary.iloc[0]["median_boosted_rounds"])}
    return selected, folds


def validate_own_history(
    train_data: pd.DataFrame, selected: dict[str, dict[str, object]], args: argparse.Namespace
) -> pd.DataFrame:
    records = []
    for service, config in selected.items():
        params = {key: value for key, value in config.items() if key != "n_estimators"}
        for fold, start, end in FOLDS:
            training = train_data.loc[train_data["datetime"] < start]
            validation = train_data.loc[train_data["datetime"].between(start, end, inclusive="left")]
            metrics, _ = fit_fold(
                training, validation, service, params, args, args.tuning_max_train_rows,
                history="own-history",
            )
            records.append({"service": service, "candidate": config["name"], "fold": fold, **metrics})
            print(f"{service} own-history {fold}: RMSE={metrics['rmse_log']:.4f}", flush=True)
    return pd.DataFrame(records)


def run_final(train_data: pd.DataFrame, test_data: pd.DataFrame, selected: dict[str, dict[str, object]], args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, list[pd.DataFrame]]:
    metrics_rows: list[dict[str, object]] = []
    importance_rows: list[pd.DataFrame] = []
    predictions: list[pd.DataFrame] = []
    sampled = sample_rows(train_data, args.max_train_rows, args.seed)
    for service, config in selected.items():
        params = {key: value for key, value in config.items() if key != "n_estimators"}
        target = SERVICES[service]["target"]
        trees = int(config["n_estimators"])
        for history in HISTORY_VARIANTS:
            print(f"Fitting {service} / {history} with {trees} trees", flush=True)
            columns = feature_columns(service, history)
            fitted = make_model(params, args, trees, None)
            started = time.perf_counter()
            fitted.fit(feature_frame(sampled, columns), sampled[target], verbose=False)
            prediction = fitted.predict(feature_frame(test_data, columns))
            metrics = score(prediction, test_data, service, TEAM_MASE_SCALE[service])
            metrics_rows.append(dict(
                service=service, history=history, train_rows=len(train_data),
                sampled_train_rows=len(sampled), test_rows=len(test_data),
                boosted_rounds=trees, fit_seconds=round(time.perf_counter() - started, 2),
                **metrics,
            ))
            importance_rows.append(pd.DataFrame({
                "service": service, "history": history, "feature": columns,
                "gain": fitted.feature_importances_,
            }).sort_values("gain", ascending=False))
            if args.write_predictions:
                output = test_data[["datetime", "zone_id", SERVICES[service]["count"], target]].copy()
                output["service"] = service
                output["history"] = history
                output["predicted_log_pickups"] = prediction
                predictions.append(output)
    return pd.DataFrame(metrics_rows), pd.concat(importance_rows, ignore_index=True), predictions


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train_data = load_frame(args.train, 2023)
    print(f"Loaded team-hourly: {len(train_data):,} training rows.", flush=True)
    selected: dict[str, dict[str, object]]
    folds = pd.DataFrame()
    config_path = args.output / "selected_config.json"
    if args.mode in ("tune", "all"):
        selected, folds = tune(train_data, args)
        folds.to_csv(args.output / "cv_metrics.csv", index=False)
        summary = folds.groupby(["service", "candidate"], as_index=False).agg(
            mean_mae_log=("mae_log", "mean"),
            mean_rmse_log=("rmse_log", "mean"),
            mean_oos_r2=("oos_r2_vs_weekly", "mean"),
            median_boosted_rounds=("boosted_rounds", "median"),
        )
        summary.to_csv(args.output / "hyperparameter_tuning.csv", index=False)
        config_path.write_text(json.dumps({
            "release_tag": "team-hourly",
            "train_release_url": TRAIN_URL,
            "test_release_url": TEST_URL,
            "expected_sha256": DATA_SHA256,
            "feature_columns": FEATURES,
            "own_history_feature_columns": {
                service: feature_columns(service, "own-history") for service in SERVICES
            },
            "final_mase_denominator_log": TEAM_MASE_SCALE,
            "selected_models": selected,
        }, indent=2), encoding="utf-8")
    else:
        selected = json.loads(config_path.read_text(encoding="utf-8"))["selected_models"]
    if args.mode in ("validate-history", "all"):
        validate_own_history(train_data, selected, args).to_csv(
            args.output / "own_history_cv_metrics.csv", index=False
        )
    if args.mode in ("final", "all"):
        test_data = load_frame(args.test, 2024)
        final_metrics, importance, predictions = run_final(train_data, test_data, selected, args)
        final_metrics.to_csv(args.output / "final_test_metrics.csv", index=False)
        importance.to_csv(args.output / "feature_importance_gain.csv", index=False)
        if predictions:
            pd.concat(predictions, ignore_index=True).to_parquet(args.output / "final_test_predictions.parquet", index=False)
        print(final_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
