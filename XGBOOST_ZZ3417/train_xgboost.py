"""Chronological XGBoost demand forecasts using the team's shared panel."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


TARGET = "target_log_pickups"
SEASONAL = "seasonal_naive_next_hour"
SERVICES = {"yellow": "yellow_pickups", "hvfhv": "fhvhv_pickups"}
SHARED_PANEL_URL = (
    "https://raw.githubusercontent.com/kc18184050/ml-ny-cars-proj/"
    "historical_mean/historical_mean/data/processed/hourly_demand_panel.parquet"
)
SHARED_PANEL_SHA256 = "e2139c5a4acba61f86121a77a0dfacd5fe9c4f9bdfb99cc54656e1e698ff98b4"
NUMERIC = [
    "pickup_lag_1h", "pickup_lag_2h", "pickup_lag_3h",
    "pickup_lag_24h", "pickup_lag_168h", "hour_of_day", "day_of_week",
    "month", "is_weekend",
]
CATEGORICAL = ["service_type", "zone_id", "borough"]
FEATURES = NUMERIC + CATEGORICAL
PANEL_COLUMNS = [
    "datetime", "zone_id", "yellow_pickups", "fhvhv_pickups", "year", "month",
    "hour", "day_of_week", "is_weekend", "is_dst_repeated_hour", "borough",
]
FOLDS = [
    ("2023-07", "2023-07-01", "2023-08-01"),
    ("2023-08", "2023-08-01", "2023-09-01"),
    ("2023-09", "2023-09-01", "2023-10-01"),
    ("2023-10", "2023-10-01", "2023-11-01"),
    ("2023-11", "2023-11-01", "2023-12-01"),
]
CANDIDATES = [
    {"name": "shallow_regularized", "learning_rate": .07, "max_depth": 6, "min_child_weight": 20., "subsample": .9, "colsample_bytree": .8, "reg_alpha": .05, "reg_lambda": 2.},
    {"name": "medium_default", "learning_rate": .05, "max_depth": 8, "min_child_weight": 10., "subsample": .8, "colsample_bytree": .8, "reg_alpha": .01, "reg_lambda": 1.},
    {"name": "deeper_regularized", "learning_rate": .04, "max_depth": 10, "min_child_weight": 20., "subsample": .8, "colsample_bytree": .9, "reg_alpha": .05, "reg_lambda": 2.},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=str,
        default=SHARED_PANEL_URL,
        help="The exact shared historical_mean panel, supplied as a local path or URL.",
    )
    parser.add_argument("--output", type=Path, default=Path("XGBOOST_ZZ3417/output"))
    parser.add_argument("--mode", choices=("cv", "tune", "final", "all"), default="all")
    parser.add_argument("--max-train-rows", type=int, default=1_000_000)
    parser.add_argument("--tuning-max-train-rows", type=int, default=100_000)
    parser.add_argument("--n-estimators", type=int, default=350)
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=.05)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--min-child-weight", type=float, default=10.)
    parser.add_argument("--subsample", type=float, default=.8)
    parser.add_argument("--colsample-bytree", type=float, default=.8)
    parser.add_argument("--reg-alpha", type=float, default=.01)
    parser.add_argument("--reg-lambda", type=float, default=1.)
    parser.add_argument("--n-jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=4525)
    parser.add_argument("--write-predictions", action="store_true")
    return parser.parse_args()


def lookup_keys(wide: pd.DataFrame, hours: int) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([
        wide["zone_id"].to_numpy(),
        (wide["datetime"] - pd.Timedelta(hours=hours)).to_numpy(),
    ])


def make_service_frame(wide: pd.DataFrame, service: str, pickup_column: str) -> pd.DataFrame:
    """Generate the shared-panel target hour with strictly historical features."""

    history = pd.Series(
        wide[pickup_column].to_numpy(dtype="float32"),
        index=pd.MultiIndex.from_frame(wide[["zone_id", "datetime"]]),
    )
    frame = wide[["datetime", "zone_id", "borough", "year", "month", "hour", "day_of_week", "is_weekend"]].rename(
        columns={"hour": "hour_of_day"}
    )
    frame["service_type"] = service
    for lag in (1, 2, 3, 24, 168):
        frame[f"pickup_lag_{lag}h"] = history.reindex(lookup_keys(wide, lag)).to_numpy()
    frame["target_pickups"] = history.to_numpy()
    frame[SEASONAL] = history.reindex(lookup_keys(wide, 168)).to_numpy()
    frame[TARGET] = np.log1p(frame["target_pickups"].clip(lower=0))
    return frame


def load_data(path: str | Path) -> pd.DataFrame:
    """Read the exact team-shared historical_mean parquet, not separate raw TLC files."""

    wide = pd.read_parquet(path, columns=PANEL_COLUMNS)
    wide["datetime"] = pd.to_datetime(wide["datetime"])
    wide = wide.loc[
        wide["year"].isin([2023, 2024]) & wide["is_dst_repeated_hour"].eq(0)
    ].sort_values(["zone_id", "datetime"]).reset_index(drop=True)
    data = pd.concat(
        [make_service_frame(wide, service, column) for service, column in SERVICES.items()],
        ignore_index=True,
    )
    # Match the Lasso/Ridge complete-lag cohort. The optional 2/3-hour lags
    # can be absent around clock changes; XGBoost handles those missing values
    # natively instead of dropping otherwise comparable test observations.
    required = [
        "pickup_lag_1h",
        "pickup_lag_24h",
        "pickup_lag_168h",
        TARGET,
        "target_pickups",
        SEASONAL,
    ]
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce").astype("float32")
    data = data.loc[data[required].notna().all(axis=1)].sort_values(
        ["service_type", "zone_id", "datetime"]
    ).reset_index(drop=True)
    if data.empty:
        raise ValueError("No complete rows remain after target and lag construction.")
    return data


def features(data: pd.DataFrame) -> pd.DataFrame:
    result = data[NUMERIC].copy()
    result["service_type"] = pd.Categorical(data["service_type"], categories=list(SERVICES))
    result["zone_id"] = pd.Categorical(data["zone_id"].astype("int16"), categories=list(range(1, 266)))
    borough = data["borough"].fillna("Unknown").astype(str)
    result["borough"] = pd.Categorical(borough, categories=sorted(borough.unique()))
    return result[FEATURES]


def balanced_sample(data: pd.DataFrame, limit: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    if len(data) <= limit:
        return data, np.ones(len(data), dtype="float32")
    groups, weights = [], []
    for label, subset in data.groupby(data["target_pickups"] > 0, sort=False):
        count = min(len(subset), limit // 2)
        sampled = subset.sample(n=count, random_state=seed + int(label))
        groups.append(sampled)
        weights.append(np.full(count, len(subset) / count, dtype="float32"))
    sampled = pd.concat(groups, ignore_index=True)
    weight = np.concatenate(weights)
    order = np.random.default_rng(seed).permutation(len(sampled))
    return sampled.iloc[order].reset_index(drop=True), weight[order]


def model(args: argparse.Namespace, trees: int, early_stop: int | None) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
        enable_categorical=True, n_estimators=trees, learning_rate=args.learning_rate,
        max_depth=args.max_depth, min_child_weight=args.min_child_weight,
        subsample=args.subsample, colsample_bytree=args.colsample_bytree,
        reg_alpha=args.reg_alpha, reg_lambda=args.reg_lambda, n_jobs=args.n_jobs,
        random_state=args.seed, early_stopping_rounds=early_stop,
    )


def score(prediction: np.ndarray, evaluation: pd.DataFrame) -> dict[str, float]:
    actual_log = evaluation[TARGET].to_numpy(dtype="float32")
    actual = np.expm1(actual_log)
    predicted = np.maximum(np.expm1(prediction), 0)
    baseline = evaluation[SEASONAL].to_numpy(dtype="float32")
    baseline_log = np.log1p(baseline)
    log_squared_error = np.square(actual_log - prediction)
    log_baseline_error = np.square(actual_log - baseline_log)
    log_mae = float(np.mean(np.abs(actual_log - prediction)))
    log_rmse = float(np.sqrt(np.mean(log_squared_error)))
    return {
        "mae": log_mae,
        "rmse": log_rmse,
        "log_mae": log_mae,
        "log_rmse": log_rmse,
        "seasonal_baseline_mae": float(np.mean(np.abs(actual_log - baseline_log))),
        "seasonal_baseline_rmse": float(np.sqrt(np.mean(log_baseline_error))),
        "mase_vs_seasonal": float(np.mean(np.abs(actual_log - prediction)) / np.mean(np.abs(actual_log - baseline_log))),
        "oos_r2_vs_seasonal": float(1 - log_squared_error.sum() / log_baseline_error.sum()),
        "pickup_mae": float(np.mean(np.abs(actual - predicted))),
        "pickup_rmse": float(np.sqrt(np.mean(np.square(actual - predicted)))),
    }


def fit_and_score(train: pd.DataFrame, validation: pd.DataFrame, args: argparse.Namespace, trees: int) -> tuple[xgb.XGBRegressor, dict[str, float], int]:
    sampled, weights = balanced_sample(train, args.max_train_rows, args.seed)
    fitted = model(args, trees, args.early_stopping_rounds)
    started = time.perf_counter()
    fitted.fit(features(sampled), sampled[TARGET], sample_weight=weights, eval_set=[(features(validation), validation[TARGET])], verbose=False)
    prediction = fitted.predict(features(validation))
    best = int(getattr(fitted, "best_iteration", trees - 1)) + 1
    metrics = score(prediction, validation)
    metrics.update(train_rows=len(train), sampled_train_rows=len(sampled), validation_rows=len(validation), boosted_rounds=best, fit_seconds=round(time.perf_counter() - started, 2))
    return fitted, metrics, best


def evaluate_folds(data: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for name, start, end in FOLDS:
        train = data.loc[data["datetime"] < start]
        valid = data.loc[data["datetime"].between(start, end, inclusive="left")]
        fitted, metrics, best = fit_and_score(train, valid, args, args.n_estimators)
        metrics["fold"] = name
        rows.append(metrics)
        print(f"{name}: log RMSE={metrics['log_rmse']:.4f}; MAE={metrics['mae']:.4f}; rounds={best}")
        del fitted
    return pd.DataFrame(rows).sort_values("fold")


def write_config(args: argparse.Namespace, trees: int) -> None:
    config = {
        "shared_panel": SHARED_PANEL_URL,
        "shared_panel_sha256": SHARED_PANEL_SHA256,
        "services": list(SERVICES),
        "training_period": "2023",
        "test_period": "all 2024",
        "selected_n_estimators": trees,
        "best_hyperparameters": {name: getattr(args, name) for name in (
            "learning_rate", "max_depth", "min_child_weight", "subsample",
            "colsample_bytree", "reg_alpha", "reg_lambda",
        )},
        "features": FEATURES,
    }
    (args.output / "selected_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def run_cv(data: pd.DataFrame, args: argparse.Namespace) -> int:
    results = evaluate_folds(data, args)
    results.to_csv(args.output / "cv_metrics.csv", index=False)
    trees = int(np.median(results["boosted_rounds"]))
    write_config(args, trees)
    return trees


def run_tuning(data: pd.DataFrame, args: argparse.Namespace) -> tuple[dict[str, object], int]:
    summary, stored = [], {}
    for candidate in CANDIDATES:
        candidate_args = argparse.Namespace(**vars(args))
        for key, value in candidate.items():
            if key != "name":
                setattr(candidate_args, key, value)
        candidate_args.max_train_rows = args.tuning_max_train_rows
        results = evaluate_folds(data, candidate_args)
        stored[candidate["name"]] = results
        summary.append({"candidate": candidate["name"], **{key: value for key, value in candidate.items() if key != "name"}, "mean_log_rmse": results["log_rmse"].mean(), "mean_mae": results["mae"].mean(), "mean_oos_r2_vs_seasonal": results["oos_r2_vs_seasonal"].mean(), "median_boosted_rounds": int(np.median(results["boosted_rounds"]))})
    tuning = pd.DataFrame(summary).sort_values(["mean_log_rmse", "mean_mae"])
    tuning.to_csv(args.output / "hyperparameter_tuning.csv", index=False)
    best = next(item for item in CANDIDATES if item["name"] == tuning.iloc[0]["candidate"])
    stored[best["name"]].to_csv(args.output / "cv_metrics.csv", index=False)
    return best, int(np.median(stored[best["name"]]["boosted_rounds"]))


def run_final(data: pd.DataFrame, args: argparse.Namespace, trees: int) -> None:
    train, test = data.loc[data["year"].eq(2023)], data.loc[data["year"].eq(2024)]
    sampled, weights = balanced_sample(train, args.max_train_rows, args.seed)
    fitted = model(args, trees, None)
    started = time.perf_counter()
    fitted.fit(features(sampled), sampled[TARGET], sample_weight=weights, verbose=False)
    prediction = fitted.predict(features(test))
    metrics = score(prediction, test)
    metrics.update(train_rows=len(train), sampled_train_rows=len(sampled), test_rows=len(test), boosted_rounds=trees, fit_seconds=round(time.perf_counter() - started, 2), evaluation_period="all 2024")
    (args.output / "final_test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"feature": FEATURES, "gain": fitted.feature_importances_}).sort_values("gain", ascending=False).to_csv(args.output / "feature_importance_gain.csv", index=False)
    scored = test[["service_type"]].copy()
    scored["_prediction"] = prediction
    by_service = []
    for service, group in scored.groupby("service_type", observed=True):
        row = score(group["_prediction"].to_numpy(), test.loc[group.index])
        row.update(service_type=service, test_rows=len(group))
        by_service.append(row)
    pd.DataFrame(by_service).to_csv(args.output / "metrics_by_service.csv", index=False)
    if args.write_predictions:
        output = test[["datetime", "service_type", "zone_id", "target_pickups"]].copy()
        output["xgboost_predicted_log_demand"] = prediction
        output["xgboost_predicted_pickups"] = np.maximum(np.expm1(prediction), 0)
        output.to_parquet(args.output / "final_test_predictions.parquet", index=False)
    print(json.dumps(metrics, indent=2))


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_data(args.input)
    print(f"Loaded {len(data):,} shared-panel rows after target/lag construction.")
    trees, final_args = args.n_estimators, argparse.Namespace(**vars(args))
    if args.mode == "cv":
        trees = run_cv(data, args)
    if args.mode in ("tune", "all"):
        best, trees = run_tuning(data, args)
        for key, value in best.items():
            if key != "name":
                setattr(final_args, key, value)
        write_config(final_args, trees)
    if args.mode in ("final", "all"):
        config_path = args.output / "selected_config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            trees = int(config["selected_n_estimators"])
            for key, value in config.get("best_hyperparameters", {}).items():
                setattr(final_args, key, value)
        run_final(data, final_args, trees)


if __name__ == "__main__":
    main()
