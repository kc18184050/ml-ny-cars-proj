"""Train and evaluate the XGBoost demand-forecasting model chronologically."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


TARGET = "target_log_pickups_next_hour"
NUMERIC_FEATURES = [
    # Forecast origin is the end of hour t; these contemporaneous aggregates
    # are available before predicting pickups in t + 1.
    "pickup_count", "dropoff_count",
    "pickup_lag_1h", "pickup_lag_2h", "pickup_lag_3h", "pickup_lag_24h", "pickup_lag_168h",
    "dropoff_lag_1h", "dropoff_lag_2h", "dropoff_lag_3h", "dropoff_lag_24h", "dropoff_lag_168h",
    "pickup_roll_mean_3h", "pickup_roll_mean_24h", "pickup_roll_mean_168h",
    "pickup_recent_trend", "hour_of_day", "day_of_week", "month", "is_weekend",
]
CATEGORICAL_FEATURES = ["service_type", "zone_id", "borough"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SEASONAL_BASELINE = "seasonal_naive_next_hour"
FOLDS = [
    ("2023-07", "2023-07-01", "2023-08-01"),
    ("2023-08", "2023-08-01", "2023-09-01"),
    ("2023-09", "2023-09-01", "2023-10-01"),
    ("2023-10", "2023-10-01", "2023-11-01"),
    ("2023-11", "2023-11-01", "2023-12-01"),
]
TUNING_CANDIDATES = [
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
        "name": "medium_default",
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 10.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.01,
        "reg_lambda": 1.0,
    },
    {
        "name": "deeper_regularized",
        "learning_rate": 0.04,
        "max_depth": 10,
        "min_child_weight": 20.0,
        "subsample": 0.8,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.05,
        "reg_lambda": 2.0,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/model_ready.parquet"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/xgboost"))
    parser.add_argument("--mode", choices=("cv", "tune", "final", "all"), default="all")
    parser.add_argument("--max-train-rows", type=int, default=1_500_000)
    parser.add_argument("--tuning-max-train-rows", type=int, default=100_000)
    parser.add_argument("--n-estimators", type=int, default=700)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--min-child-weight", type=float, default=10.0)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--reg-alpha", type=float, default=0.01)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--n-jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=4525)
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    columns = list(dict.fromkeys(["hour", "service_type", "zone_id", "borough", "pickup_count", "dropoff_count", "target_pickups_next_hour", TARGET] + FEATURES))
    data = pd.read_parquet(path, columns=columns)
    data["hour"] = pd.to_datetime(data["hour"])
    data = data.sort_values(["service_type", "zone_id", "hour"]).reset_index(drop=True)
    # Target at t + 1 should be benchmarked against the same target hour one
    # week earlier: pickup(t + 1 - 168h) = pickup(t - 167h).
    data[SEASONAL_BASELINE] = data.groupby(["service_type", "zone_id"], sort=False)["pickup_count"].shift(167)
    for column in NUMERIC_FEATURES + [TARGET, "target_pickups_next_hour", SEASONAL_BASELINE]:
        data[column] = pd.to_numeric(data[column], errors="coerce").astype("float32")
    complete = data[TARGET].notna() & data[NUMERIC_FEATURES].notna().all(axis=1) & data[SEASONAL_BASELINE].notna()
    data = data.loc[complete].reset_index(drop=True)
    if data.empty:
        raise ValueError("No rows remain after removing incomplete target/lag features.")
    return data


def to_feature_frame(data: pd.DataFrame) -> pd.DataFrame:
    result = data[NUMERIC_FEATURES].copy()
    result["service_type"] = pd.Categorical(data["service_type"], categories=["yellow", "green", "fhv"])
    result["zone_id"] = pd.Categorical(data["zone_id"].astype("int16"), categories=list(range(1, 266)))
    borough = data["borough"].fillna("Unknown").astype(str)
    result["borough"] = pd.Categorical(borough, categories=sorted(borough.unique()))
    return result[FEATURES]


def balanced_sample(data: pd.DataFrame, max_rows: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Sample zeros and positive-demand rows separately, with inverse-frequency weights."""

    if len(data) <= max_rows:
        return data, np.ones(len(data), dtype="float32")

    positive = data["target_pickups_next_hour"] > 0
    groups = []
    weights = []
    for label, subset in data.groupby(positive, sort=False):
        desired = min(len(subset), max_rows // 2)
        sampled = subset.sample(n=desired, random_state=seed + int(label))
        groups.append(sampled)
        weights.append(np.full(len(sampled), len(subset) / len(sampled), dtype="float32"))
    sampled = pd.concat(groups, ignore_index=True)
    sample_weight = np.concatenate(weights)
    permutation = np.random.default_rng(seed).permutation(len(sampled))
    return sampled.iloc[permutation].reset_index(drop=True), sample_weight[permutation]


def make_model(args: argparse.Namespace, n_estimators: int, early_stopping_rounds: int | None) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        enable_categorical=True,
        n_estimators=n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        min_child_weight=args.min_child_weight,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        n_jobs=args.n_jobs,
        random_state=args.seed,
        early_stopping_rounds=early_stopping_rounds,
    )


def score(predicted_log: np.ndarray, evaluation: pd.DataFrame) -> dict[str, float]:
    actual_log = evaluation[TARGET].to_numpy(dtype="float32")
    actual = np.expm1(actual_log)
    predicted = np.maximum(np.expm1(predicted_log), 0)
    baseline = evaluation[SEASONAL_BASELINE].to_numpy(dtype="float32")
    squared_error = np.square(actual - predicted)
    baseline_squared_error = np.square(actual - baseline)
    return {
        "log_rmse": float(np.sqrt(np.mean(np.square(actual_log - predicted_log)))),
        "mae": float(np.mean(np.abs(actual - predicted))),
        "rmse": float(np.sqrt(np.mean(squared_error))),
        "seasonal_baseline_mae": float(np.mean(np.abs(actual - baseline))),
        "seasonal_baseline_rmse": float(np.sqrt(np.mean(baseline_squared_error))),
        "mase_vs_seasonal": float(np.mean(np.abs(actual - predicted)) / np.mean(np.abs(actual - baseline))),
        "oos_r2_vs_seasonal": float(1 - squared_error.sum() / baseline_squared_error.sum()),
    }


def fit_and_score(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    args: argparse.Namespace,
    n_estimators: int,
) -> tuple[xgb.XGBRegressor, dict[str, float], int]:
    sampled_train, sample_weight = balanced_sample(train, args.max_train_rows, args.seed)
    model = make_model(args, n_estimators=n_estimators, early_stopping_rounds=args.early_stopping_rounds)
    started = time.perf_counter()
    model.fit(
        to_feature_frame(sampled_train),
        sampled_train[TARGET],
        sample_weight=sample_weight,
        eval_set=[(to_feature_frame(validation), validation[TARGET])],
        verbose=False,
    )
    elapsed = time.perf_counter() - started
    prediction = model.predict(to_feature_frame(validation))
    metrics = score(prediction, validation)
    best_iteration = int(getattr(model, "best_iteration", n_estimators - 1)) + 1
    metrics.update(
        train_rows=int(len(train)),
        sampled_train_rows=int(len(sampled_train)),
        validation_rows=int(len(validation)),
        boosted_rounds=best_iteration,
        fit_seconds=round(elapsed, 2),
    )
    return model, metrics, best_iteration


def evaluate_folds(data: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for fold_name, validation_start, validation_end in FOLDS:
        train = data.loc[data["hour"] < validation_start]
        validation = data.loc[data["hour"].between(validation_start, validation_end, inclusive="left")]
        model, metrics, best_iteration = fit_and_score(train, validation, args, args.n_estimators)
        metrics["fold"] = fold_name
        rows.append(metrics)
        print(f"{fold_name}: log RMSE={metrics['log_rmse']:.4f}; MAE={metrics['mae']:.4f}; rounds={best_iteration}")
        del model

    return pd.DataFrame(rows).sort_values("fold")


def run_cv(data: pd.DataFrame, args: argparse.Namespace) -> int:
    results = evaluate_folds(data, args)
    results.to_csv(args.output / "cv_metrics.csv", index=False)
    selected_trees = int(np.median(results["boosted_rounds"]))
    config = {
        "selected_n_estimators": selected_trees,
        "best_hyperparameters": {
            name: getattr(args, name)
            for name in ("learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda")
        },
        "parameters": vars(args),
        "features": FEATURES,
    }
    (args.output / "selected_config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    print(f"Saved chronological CV metrics; selected {selected_trees} boosting rounds.")
    return selected_trees


def run_tuning(data: pd.DataFrame, args: argparse.Namespace) -> tuple[argparse.Namespace, int]:
    """Search a compact, course-relevant XGBoost parameter grid chronologically."""

    summary = []
    candidate_results: dict[str, pd.DataFrame] = {}
    for candidate in TUNING_CANDIDATES:
        candidate_args = argparse.Namespace(**vars(args))
        for name, value in candidate.items():
            if name != "name":
                setattr(candidate_args, name, value)
        candidate_args.max_train_rows = args.tuning_max_train_rows
        results = evaluate_folds(data, candidate_args)
        candidate_results[candidate["name"]] = results
        summary.append(
            {
                "candidate": candidate["name"],
                **{name: value for name, value in candidate.items() if name != "name"},
                "mean_log_rmse": results["log_rmse"].mean(),
                "mean_mae": results["mae"].mean(),
                "mean_oos_r2_vs_seasonal": results["oos_r2_vs_seasonal"].mean(),
                "median_boosted_rounds": int(np.median(results["boosted_rounds"])),
            }
        )

    tuning = pd.DataFrame(summary).sort_values(["mean_log_rmse", "mean_mae"])
    tuning.to_csv(args.output / "hyperparameter_tuning.csv", index=False)
    best_name = tuning.iloc[0]["candidate"]
    best_candidate = next(item for item in TUNING_CANDIDATES if item["name"] == best_name)
    best_results = candidate_results[best_name]
    best_results.to_csv(args.output / "cv_metrics.csv", index=False)
    selected_trees = int(np.median(best_results["boosted_rounds"]))
    best_hyperparameters = {name: value for name, value in best_candidate.items() if name != "name"}
    config = {
        "selected_candidate": best_name,
        "selected_n_estimators": selected_trees,
        "best_hyperparameters": best_hyperparameters,
        "parameters": vars(args),
        "features": FEATURES,
    }
    (args.output / "selected_config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    print(f"Selected {best_name}; {selected_trees} boosting rounds.")
    return best_candidate, selected_trees


def subgroup_metrics(evaluation: pd.DataFrame, prediction: np.ndarray, output_dir: Path) -> None:
    reviewed = evaluation[["hour", "service_type", "borough", "target_pickups_next_hour", TARGET, SEASONAL_BASELINE]].copy()
    reviewed["xgboost_predicted_pickups"] = np.maximum(np.expm1(prediction), 0)
    reviewed["forecast_hour_of_day"] = (reviewed["hour"] + pd.Timedelta(hours=1)).dt.hour
    reviewed["demand_band"] = np.where(
        reviewed["target_pickups_next_hour"] >= reviewed["target_pickups_next_hour"].quantile(0.9),
        "top_demand_decile",
        "other_demand",
    )
    reviewed["peak_period"] = np.where(
        reviewed["forecast_hour_of_day"].isin([7, 8, 9, 16, 17, 18, 19]),
        "peak",
        "off_peak",
    )

    def aggregate(frame: pd.DataFrame) -> pd.Series:
        predicted_log = np.log1p(frame["xgboost_predicted_pickups"].to_numpy(dtype="float32"))
        return pd.Series(score(predicted_log, frame))

    for name, group in {
        "metrics_by_service.csv": reviewed.groupby("service_type", observed=True),
        "metrics_by_borough.csv": reviewed.groupby(reviewed["borough"].fillna("Unknown"), observed=True),
        "metrics_by_peak_period.csv": reviewed.groupby("peak_period", observed=True),
        "metrics_by_demand_band.csv": reviewed.groupby("demand_band", observed=True),
    }.items():
        group.apply(aggregate, include_groups=False).reset_index().to_csv(output_dir / name, index=False)


def run_final(data: pd.DataFrame, args: argparse.Namespace, selected_trees: int) -> None:
    train = data.loc[data["hour"] < "2024-01-01"]
    test = data.loc[data["hour"].between("2024-01-01", "2024-02-01", inclusive="left")]
    sampled_train, sample_weight = balanced_sample(train, args.max_train_rows, args.seed)
    model = make_model(args, n_estimators=selected_trees, early_stopping_rounds=None)
    started = time.perf_counter()
    model.fit(to_feature_frame(sampled_train), sampled_train[TARGET], sample_weight=sample_weight, verbose=False)
    fit_seconds = time.perf_counter() - started
    prediction = model.predict(to_feature_frame(test))
    metrics = score(prediction, test)
    metrics.update(
        train_rows=int(len(train)),
        sampled_train_rows=int(len(sampled_train)),
        test_rows=int(len(test)),
        boosted_rounds=selected_trees,
        fit_seconds=round(fit_seconds, 2),
    )
    (args.output / "final_test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions = test[["hour", "service_type", "zone_id", "target_pickups_next_hour"]].copy()
    predictions["xgboost_predicted_log_demand"] = prediction
    predictions["xgboost_predicted_pickups"] = np.maximum(np.expm1(prediction), 0)
    predictions.to_parquet(args.output / "final_test_predictions.parquet", index=False)
    subgroup_metrics(test, prediction, args.output)
    importance = pd.DataFrame(
        {"feature": FEATURES, "gain": model.feature_importances_}
    ).sort_values("gain", ascending=False)
    importance.to_csv(args.output / "feature_importance_gain.csv", index=False)
    # Save the native booster rather than the sklearn wrapper. This remains
    # portable across XGBoost releases and avoids sklearn-mixin metadata issues.
    model.get_booster().save_model(args.output / "xgboost_final_model.json")
    print(json.dumps(metrics, indent=2))


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_data(args.input)
    print(f"Loaded {len(data):,} complete feature rows.")
    selected_trees = args.n_estimators
    final_args = argparse.Namespace(**vars(args))
    if args.mode == "cv":
        selected_trees = run_cv(data, args)
    if args.mode in ("tune", "all"):
        best_candidate, selected_trees = run_tuning(data, args)
        for name, value in best_candidate.items():
            if name != "name":
                setattr(final_args, name, value)
    if args.mode in ("final", "all"):
        config_path = args.output / "selected_config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            selected_trees = int(config["selected_n_estimators"])
            for name, value in config.get("best_hyperparameters", {}).items():
                setattr(final_args, name, value)
        run_final(data, final_args, selected_trees)


if __name__ == "__main__":
    main()

