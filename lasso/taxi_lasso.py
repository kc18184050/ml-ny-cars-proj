"""Compare Lasso models on the shared NYC taxi zone-hour panel.

Run with: python taxi_lasso.py [hourly_demand_panel.parquet]
Dependencies: numpy, pandas, scipy, pyarrow, scikit-learn, psutil.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PANEL_URL = (
    "https://raw.githubusercontent.com/kc18184050/ml-ny-cars-proj/"
    "historical_mean/historical_mean/data/processed/hourly_demand_panel.parquet"
)
KEY = ["zone_id", "datetime"]
CATEGORIES = ["zone_id", "hour", "day_of_week"]
EXPANDED_CATEGORIES = [*CATEGORIES, "borough", "holiday"]
MONTH_FEATURES = ["month_sin", "month_cos"]
TARGETS = {"Yellow Taxi": "log_yellow_pickups", "HVFHV": "log_fhvhv_pickups"}
LAG_HOURS = (1, 24, 168)
ALPHAS = (0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001, 0.00003, 0.00001, 0.000003)
MATCHED = "Matched Ridge features"
EXPANDED = "Expanded features"


def prepare_panel(source):
    columns = list(dict.fromkeys(KEY + CATEGORIES + ["year", "borough", "is_dst_repeated_hour"]
                                 + list(TARGETS.values())))
    panel = source[columns] if isinstance(source, pd.DataFrame) else pd.read_parquet(source, columns=columns)
    panel = panel.loc[panel["is_dst_repeated_hour"].eq(0) & panel["year"].isin([2023, 2024])].copy()
    panel["datetime"] = pd.to_datetime(panel["datetime"])
    history = panel.set_index(KEY, verify_integrity=True)[list(TARGETS.values())]
    predictors = {target: [] for target in TARGETS.values()}
    additional = {target: [] for target in TARGETS.values()}

    for hours in (*LAG_HOURS, 2, 3):
        past_keys = pd.MultiIndex.from_arrays([
            panel["zone_id"], panel["datetime"] - pd.Timedelta(hours=hours),
        ])
        past = history.reindex(past_keys)
        for target in TARGETS.values():
            name = f"{target}_lag_{hours}"
            panel[name] = past[target].to_numpy()
            (predictors if hours in LAG_HOURS else additional)[target].append(name)

    month_angle = 2 * np.pi * (panel["datetime"].dt.month - 1) / 12
    panel["month_sin"] = np.sin(month_angle)
    panel["month_cos"] = np.cos(month_angle)
    holidays = USFederalHolidayCalendar().holidays(start="2023-01-01", end="2024-12-31")
    panel["holiday"] = panel["datetime"].dt.normalize().isin(holidays)
    ordered = history.sort_index().reset_index(level="zone_id")
    by_zone = ordered.groupby("zone_id", sort=False)[list(TARGETS.values())]
    # The left-closed windows end immediately before the forecast's target hour.
    mean_24h = by_zone.rolling("24h", closed="left", min_periods=1).mean().reindex(history.index)
    mean_6h = by_zone.rolling("6h", closed="left", min_periods=1).mean().reindex(history.index)
    for target in TARGETS.values():
        mean_name = f"{target}_mean_24h"
        trend_name = f"{target}_mean_6h_minus_24h"
        panel[mean_name] = mean_24h[target].to_numpy()
        panel[trend_name] = (mean_6h[target] - mean_24h[target]).to_numpy()
        additional[target].extend([mean_name, trend_name])

    training = panel.loc[panel["year"].eq(2023)]
    weekly_scales = {
        target: (training[target] - training[lags[-1]]).abs().mean()
        for target, lags in predictors.items()
    }
    all_lags = [lag for lags in predictors.values() for lag in lags]
    matched = panel.dropna(subset=all_lags + list(TARGETS.values())).reset_index(drop=True)
    expanded = {target: predictors[target] + additional[target] for target in TARGETS.values()}
    return matched, {MATCHED: predictors, EXPANDED: expanded}, weekly_scales


def fit_preprocessing(train, lags, categories):
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore")
    numeric = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    encoder.fit(train[categories])
    numeric.fit(train[lags])
    return encoder, numeric


def design_matrix(data, lags, categories, encoder, numeric):
    encoded = encoder.transform(data[categories])
    scaled = sparse.csr_matrix(numeric.transform(data[lags]))
    return sparse.hstack([encoded, scaled], format="csr")


def compact_design(matrix, target):
    """Build the same centered least-squares objective from its moments.

    The compact design has the same normalized Gram matrix and feature-target
    products as the original. Lasso can then reuse it for every alpha without
    scanning millions of zone-hours per solver iteration.
    """
    rows, features = matrix.shape
    feature_mean = np.asarray(matrix.mean(axis=0)).ravel()
    target_mean = target.mean()
    covariance = (matrix.T @ matrix).toarray() / rows - np.outer(feature_mean, feature_mean)
    cross = np.asarray(matrix.T @ target).ravel() / rows - feature_mean * target_mean
    return compact_from_moments(covariance, cross, feature_mean, target_mean)


def compact_from_moments(covariance, cross, feature_mean, target_mean):
    features = len(feature_mean)
    values, vectors = np.linalg.eigh(covariance)
    keep = values > np.finfo(float).eps * features * max(values[-1], 1)
    if not keep.any():
        return np.zeros((1, features)), np.zeros(1), feature_mean, target_mean
    roots = np.sqrt(values[keep])
    basis = vectors[:, keep].T
    scale = np.sqrt(len(roots))
    reduced = scale * roots[:, None] * basis
    response = scale * (basis @ cross) / roots
    return reduced, response, feature_mean, target_mean


def fit_alphas(train_matrix, target, alphas):
    design, response, feature_mean, target_mean = compact_design(train_matrix, target)
    model = Lasso(fit_intercept=False, warm_start=True, max_iter=20000, tol=1e-7)
    for alpha in alphas:
        model.set_params(alpha=alpha).fit(design, response)
        coefficients = model.coef_.copy()
        intercept = target_mean - feature_mean @ coefficients
        yield alpha, coefficients, intercept


def error_metrics(residuals):
    return np.abs(residuals).mean(), np.sqrt(np.square(residuals).mean())


def tune(train, target, lags, categories):
    scores = []
    for start in pd.date_range("2023-07-01", "2023-11-01", freq="MS"):
        end = start + pd.offsets.MonthBegin(1)
        fit = train.loc[train["datetime"].lt(start)]
        valid = train.loc[train["datetime"].ge(start) & train["datetime"].lt(end)]
        if fit.empty or valid.empty:
            raise ValueError(f"Missing training or validation rows for {start:%Y-%m}.")
        preprocessing = fit_preprocessing(fit, lags, categories)
        fit_matrix = design_matrix(fit, lags, categories, *preprocessing)
        valid_matrix = design_matrix(valid, lags, categories, *preprocessing)
        actual = valid[target].to_numpy()
        for alpha, weights, intercept in fit_alphas(fit_matrix, fit[target].to_numpy(), ALPHAS):
            mae, rmse = error_metrics(actual - (valid_matrix @ weights + intercept))
            scores.append({"Month": start.strftime("%Y-%m"), "Alpha": alpha, "MAE": mae,
                           "RMSE": rmse, "Nonzero coefficients": np.count_nonzero(weights)})

    folds = pd.DataFrame(scores)
    summary = folds.groupby("Alpha", as_index=False).agg(
        MAE=("MAE", "mean"), RMSE=("RMSE", "mean"),
        mean_nonzero=("Nonzero coefficients", "mean"),
    ).sort_values(["MAE", "Alpha"], ascending=[True, False])
    return float(summary.iloc[0]["Alpha"]), folds, summary


@contextmanager
def measure_resources():
    process = psutil.Process()
    stop = Event()
    start_rss = process.memory_info().rss
    measured = {"peak": start_rss}

    def sample():
        while not stop.wait(0.01):
            measured["peak"] = max(measured["peak"], process.memory_info().rss)

    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    start = perf_counter()
    try:
        yield measured
    finally:
        measured["seconds"] = perf_counter() - start
        end_rss = process.memory_info().rss
        stop.set()
        sampler.join()
        measured["peak"] = max(measured["peak"], end_rss)
        measured["peak MiB"] = measured["peak"] / 1024**2
        measured["increase MiB"] = (measured["peak"] - start_rss) / 1024**2


def fit_and_score(train, test, target, lags, categories, alpha):
    with measure_resources() as fitting:
        preprocessing = fit_preprocessing(train, lags, categories)
        train_matrix = design_matrix(train, lags, categories, *preprocessing)
        _, weights, intercept = next(fit_alphas(train_matrix, train[target].to_numpy(), [alpha]))
        design_mb = (train_matrix.data.nbytes + train_matrix.indices.nbytes
                     + train_matrix.indptr.nbytes) / 1024**2
    del train_matrix
    with measure_resources() as predicting:
        test_matrix = design_matrix(test, lags, categories, *preprocessing)
        predictions = test_matrix @ weights + intercept
    residuals = test[target].to_numpy() - predictions
    mae, rmse = error_metrics(residuals)
    names = [*preprocessing[0].get_feature_names_out(), *lags]
    coefficients = pd.DataFrame({"Feature": ["Intercept", *names],
                                 "Coefficient": [intercept, *weights]})
    return residuals, {
        "MAE": mae, "RMSE": rmse, "Training rows": len(train), "Test rows": len(test),
        "Nonzero coefficients": np.count_nonzero(weights), "Fit seconds": fitting["seconds"],
        "Prediction seconds": predicting["seconds"], "Training matrix MiB": design_mb,
        "Fit peak RSS MiB": fitting["peak MiB"], "Predict peak RSS MiB": predicting["peak MiB"],
        "Fit peak increase MiB": fitting["increase MiB"],
        "Predict peak increase MiB": predicting["increase MiB"],
    }, coefficients


def subgroup_scores(train, test, target, residuals):
    demand = test[target]
    median, high, busy = train[target].quantile([0.50, 0.90, 0.95])
    groups = {
        "Borough": test["borough"], "Hour": test["hour"],
        "Demand": np.select([demand.eq(0), demand.le(median), demand.le(high)],
                            ["zero", "low", "medium"], default="high"),
        "Busy period": demand.ge(busy),
    }
    errors = pd.Series(residuals, index=test.index)
    rows = []
    for group, labels in groups.items():
        for value, subset in errors.groupby(labels, dropna=False):
            mae, rmse = error_metrics(subset.to_numpy())
            rows.append({"Group": group, "Value": value, "Rows": len(subset),
                         "MAE": mae, "RMSE": rmse})
    return pd.DataFrame(rows)


def evaluate_feature_set(train, test, predictors, categories, weekly_scales, feature_set):
    scores, folds, sweeps, slices, coefficients, sizes = [], [], [], [], [], []
    calendar = MONTH_FEATURES if feature_set == EXPANDED else []
    both_lags = [lag for group in predictors.values() for lag in group] + calendar

    for service, target in TARGETS.items():
        print(f"Tuning {service}: {feature_set}...", flush=True)
        own_lags = predictors[target] + calendar
        alpha, validation, sweep = tune(train, target, own_lags, categories)
        folds.append(validation.assign(Target=service))
        sweeps.append(sweep.assign(Target=service))
        for label, lags in [(f"{service} history only", own_lags), ("Yellow Taxi + HVFHV history", both_lags)]:
            residuals, score, weights = fit_and_score(train, test, target, lags, categories, alpha)
            weekly_scale = weekly_scales[target]
            scores.append({"Target": service, "Inputs": label, "Alpha": alpha,
                           "Weekly MASE": score["MAE"] / weekly_scale if weekly_scale > 0 else np.nan,
                           **score})
            slices.append(subgroup_scores(train, test, target, residuals).assign(
                Target=service, Inputs=label,
            ))
            coefficients.append(weights.assign(Target=service, Inputs=label, FeatureSet=feature_set))
            if feature_set == MATCHED and lags == own_lags:
                sizes.append({"Target": service, "Training months": 12, **score})
                for months in [3, 6]:
                    cutoff = pd.Timestamp("2024-01-01") - pd.DateOffset(months=months)
                    recent = train.loc[train["datetime"].ge(cutoff)]
                    if not recent.empty:
                        _, recent_score, _ = fit_and_score(recent, test, target, own_lags, categories, alpha)
                        sizes.append({"Target": service, "Training months": months, **recent_score})
    result = {"test_scores": pd.DataFrame(scores), "validation_folds": pd.concat(folds, ignore_index=True),
              "alpha_sweep": pd.concat(sweeps, ignore_index=True),
              "test_slices": pd.concat(slices, ignore_index=True),
              "coefficients": pd.concat(coefficients, ignore_index=True)}
    if sizes:
        result["training_size"] = pd.DataFrame(sizes).sort_values(["Target", "Training months"])
    return result


def run(source, output):
    panel, predictors, weekly_scales = prepare_panel(source)
    train = panel.loc[panel["year"].eq(2023)]
    test = panel.loc[panel["year"].eq(2024)]
    if train.empty or test.empty:
        raise ValueError("The shared panel needs both 2023 and 2024 rows with all six matched lags.")

    matched = evaluate_feature_set(train, test, predictors[MATCHED], CATEGORIES, weekly_scales, MATCHED)
    expanded = evaluate_feature_set(train, test, predictors[EXPANDED], EXPANDED_CATEGORIES,
                                    weekly_scales, EXPANDED)
    coefficient_table = pd.concat([matched.pop("coefficients"), expanded.pop("coefficients")],
                                  ignore_index=True)
    seasonal = []
    for service, target in TARGETS.items():
        lag = predictors[MATCHED][target][-1]
        mae, rmse = error_metrics(test[target].to_numpy() - test[lag].to_numpy())
        scale = weekly_scales[target]
        seasonal.append({"Target": service, "MAE": mae, "RMSE": rmse, "Training seasonal MAE": scale,
                         "Weekly MASE": mae / scale if scale > 0 else np.nan, "Test rows": len(test)})
    yellow, hvfhv = TARGETS.values()
    correlation = train[[yellow, hvfhv]].corr().iat[0, 1]
    comparison = pd.concat([matched["test_scores"].assign(FeatureSet=MATCHED),
                            expanded["test_scores"].assign(FeatureSet=EXPANDED)], ignore_index=True)

    output.mkdir(parents=True, exist_ok=True)
    summaries = {**matched, "expanded_validation_folds": expanded["validation_folds"],
                 "expanded_alpha_sweep": expanded["alpha_sweep"], "expanded_test_slices": expanded["test_slices"],
                 "feature_set_comparison": comparison, "coefficients": coefficient_table,
                 "seasonal_baseline": pd.DataFrame(seasonal),
                 "service_correlation": pd.DataFrame([{"Sample": "Matched 2023 training zone-hours",
                                                         "Rows": len(train), "Pearson log demand": correlation}])}
    for name, table in summaries.items():
        table.to_csv(output / f"{name}.csv", index=False)
    print(comparison[["Target", "FeatureSet", "Inputs", "Alpha", "MAE", "RMSE", "Weekly MASE", "Test rows"]]
          .to_string(index=False))
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", nargs="?", default=PANEL_URL, help="Shared Parquet file or URL")
    parser.add_argument("--output", type=Path, default=Path("lasso_results"))
    args = parser.parse_args()
    run(args.panel, args.output)
