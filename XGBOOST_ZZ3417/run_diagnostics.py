"""Run the subgroup, training-window and one-at-a-time XGBoost experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

from train_xgboost import (
    FEATURES, HISTORY_VARIANTS, SERVICES, TEAM_MASE_SCALE, TEST_URL, TRAIN_URL,
    feature_columns, feature_frame, load_frame, make_model, sample_rows, score,
)

BOROUGHS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten_Island"]
WINDOWS = (3, 6, 12)
MIB = 1024**2


class Measure:
    """Sample process RSS throughout one phase, then retain the peak."""

    def __enter__(self):
        self.process = psutil.Process()
        self.start_rss = self.peak = self.process.memory_info().rss
        self.done = Event()
        self.worker = Thread(target=self.poll, daemon=True)
        self.worker.start()
        self.start = perf_counter()
        return self

    def poll(self):
        while not self.done.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *_):
        self.seconds = perf_counter() - self.start
        self.done.set()
        self.worker.join()
        self.peak = max(self.peak, self.process.memory_info().rss)

    def metrics(self, phase):
        return {
            f"{phase}_seconds": self.seconds,
            f"{phase}_peak_rss_mib": self.peak / MIB,
            f"{phase}_additional_rss_mib": (self.peak - self.start_rss) / MIB,
        }


def slices(test: pd.DataFrame, prediction: np.ndarray, service: str, cutoffs: np.ndarray):
    counts = test[SERVICES[service]["count"]].to_numpy()
    flags = test[BOROUGHS].to_numpy(dtype=bool)
    borough = np.select(flags.T, BOROUGHS, default="Other")
    borough[flags.sum(axis=1) != 1] = "Other"
    low, medium, busy = cutoffs
    actual = test[SERVICES[service]["target"]].to_numpy()
    residual = prediction - actual
    groups = {
        "borough": borough,
        "hour": test["datetime"].dt.hour.to_numpy(),
        "demand_level": np.select(
            [counts == 0, counts <= low, counts <= medium],
            ["zero", "low", "medium"], default="high",
        ),
        "unusually_busy": np.where(counts >= busy, "yes", "no"),
    }
    for dimension, labels in groups.items():
        for level in np.unique(labels):
            error = residual[labels == level]
            mae = float(np.mean(np.abs(error)))
            yield {
                "dimension": dimension, "level": level, "rows": len(error),
                "mae_log": mae, "rmse_log": float(np.sqrt(np.mean(error**2))),
                "mase_vs_weekly": mae / TEAM_MASE_SCALE[service],
                "bias_log": float(np.mean(error)),
            }


def benchmark(train, test, selected, args):
    window_results, slice_results, thresholds = [], [], []
    test_start = pd.Timestamp("2024-01-01")
    for service, config in selected.items():
        count_column = SERVICES[service]["count"]
        target = SERVICES[service]["target"]
        positive_counts = train.loc[train[count_column] > 0, count_column].to_numpy()
        cutoffs = np.quantile(positive_counts, [1 / 3, 2 / 3, 0.95], method="higher")
        thresholds.append(dict(service=service, low_max=cutoffs[0], medium_max=cutoffs[1],
                               busy_min=cutoffs[2], positive_training_rows=len(positive_counts)))
        params = {k: v for k, v in config.items() if k != "n_estimators"}
        for months in WINDOWS:
            start = test_start - pd.DateOffset(months=months)
            eligible = train.loc[train["datetime"] >= start]
            sampled = sample_rows(eligible, args.max_train_rows, args.seed)
            histories = HISTORY_VARIANTS if months == WINDOWS[-1] else ("both-services",)
            for history in histories:
                print(f"{service} {history}: fitting {months} months ({len(sampled):,} rows)", flush=True)
                cols = feature_columns(service, history)
                fitted = make_model(params, args, config["n_estimators"], None)
                with Measure() as fit:
                    fitted.fit(feature_frame(sampled, cols), sampled[target], verbose=False)
                with Measure() as predict:
                    prediction = fitted.predict(feature_frame(test, cols))
                if history == "both-services":
                    window_results.append({
                        "service": service, "history": history, "train_months": months,
                        "train_start": start.date().isoformat(), "eligible_train_rows": len(eligible),
                        "fitted_train_rows": len(sampled), "n_estimators": config["n_estimators"],
                        "n_jobs": args.n_jobs, **fit.metrics("fit"), **predict.metrics("predict"),
                        **score(prediction, test, service, TEAM_MASE_SCALE[service]),
                    })
                if months == WINDOWS[-1]:
                    slice_results.extend(dict(service=service, history=history, **row)
                                         for row in slices(test, prediction, service, cutoffs))
                del fitted, prediction
    return {
        "training_window_benchmark": window_results,
        "test_subgroups": slice_results,
        "demand_thresholds": thresholds,
    }


def sweep_grid(config):
    """Use two alternatives around the published control for every parameter."""
    trees = config["n_estimators"]
    depth = config["max_depth"]
    rate = config["learning_rate"]
    return {
        "n_estimators": (round(trees * .5), trees, round(trees * 1.25)),
        "learning_rate": (rate / 2, rate, rate * 2),
        "max_depth": (depth - 2, depth, depth + 2),
        "min_child_weight": (5, config["min_child_weight"], 50),
        "subsample": (.6, config["subsample"], 1.0),
        "colsample_bytree": (.6, config["colsample_bytree"], 1.0),
        "reg_alpha": (0.0, config["reg_alpha"], .25),
        "reg_lambda": (.5, config["reg_lambda"], 6.0),
    }


def sweep(train, selected, args):
    # November is the last published 2023 validation fold. Keep its entire
    # validation cohort and use the same pre-November sample for every setting.
    start, end = pd.Timestamp("2023-11-01"), pd.Timestamp("2023-12-01")
    eligible = train.loc[train["datetime"] < start]
    sampled = sample_rows(eligible, args.sweep_train_rows, args.seed)
    valid = train.loc[train["datetime"].between(start, end, inclusive="left")]
    results = []
    train_x = feature_frame(sampled, FEATURES)
    valid_x = feature_frame(valid, FEATURES)
    for service, config in selected.items():
        target = SERVICES[service]["target"]
        actual = valid[target].to_numpy()
        params = {k: v for k, v in config.items() if k != "n_estimators"}
        trees = config["n_estimators"]
        grid = sweep_grid(config)
        # Each prefix is itself a complete fit at that tree count. Training to
        # the largest prefix once eliminates redundant identical boosting rounds.
        print(f"{service} sweeping tree-count prefixes", flush=True)
        prefix_model = make_model(params, args, max(grid["n_estimators"]), None)
        prefix_model.fit(train_x, sampled[target], verbose=False)
        control = prefix_model.predict(valid_x, iteration_range=(0, trees))
        for parameter, values in grid.items():
            for value in values:
                if value == config[parameter]:
                    prediction = control
                elif parameter == "n_estimators":
                    prediction = prefix_model.predict(valid_x, iteration_range=(0, value))
                else:
                    print(f"{service} sweeping {parameter}={value:g}", flush=True)
                    fitted = make_model({**params, parameter: value}, args, trees, None)
                    fitted.fit(train_x, sampled[target], verbose=False)
                    prediction = fitted.predict(valid_x)
                    del fitted
                error = prediction - actual
                results.append({
                    "service": service, "history": "both-services", "fold": "2023-11",
                    "parameter": parameter, "value": value, "control_value": config[parameter],
                    "is_control": value == config[parameter], "eligible_train_rows": len(eligible),
                    "fitted_train_rows": len(sampled), "validation_rows": len(valid),
                    "mae_log": float(np.mean(np.abs(error))),
                    "rmse_log": float(np.sqrt(np.mean(error**2))),
                })
        del prefix_model
    return {"hyperparameter_sweeps": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("benchmark", "sweep"), required=True)
    parser.add_argument("--train", default=TRAIN_URL)
    parser.add_argument("--test", default=TEST_URL)
    parser.add_argument("--output", type=Path, default=Path("XGBOOST_ZZ3417/team_hourly_results"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--service", choices=SERVICES)
    parser.add_argument("--max-train-rows", type=int, default=1_500_000)
    parser.add_argument("--sweep-train-rows", type=int, default=100_000)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=4525)
    args = parser.parse_args()
    path = args.config or args.output / "selected_config.json"
    selected = json.loads(path.read_text(encoding="utf-8"))["selected_models"]
    if args.service:
        selected = {args.service: selected[args.service]}
    train = load_frame(args.train, 2023)
    if args.experiment == "sweep":
        results = sweep(train, selected, args)
    else:
        test = load_frame(args.test, 2024)
        results = benchmark(train, test, selected, args)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        target = args.output / f"{name}.csv"
        pd.DataFrame(rows).to_csv(target, index=False)
        print(f"Wrote {target} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
