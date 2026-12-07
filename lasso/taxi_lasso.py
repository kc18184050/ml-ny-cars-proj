"""Compare Lasso models on the shared NYC taxi zone-hour panel.

Run with: python taxi_lasso.py [hourly_demand_panel.parquet]
Dependencies: numpy, pandas, pyarrow, scikit-learn.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Lasso
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PANEL_URL = (
    "https://raw.githubusercontent.com/kc18184050/ml-ny-cars-proj/"
    "historical_mean/historical_mean/data/processed/hourly_demand_panel.parquet"
)
KEY = ["zone_id", "datetime"]
CATEGORIES = ["zone_id", "hour", "day_of_week"]
TARGETS = {"Yellow Taxi": "log_yellow_pickups", "HVFHV": "log_fhvhv_pickups"}
LAG_HOURS = (1, 24, 168)
ALPHAS = (0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001, 0.00003, 0.00001, 0.000003)


def prepare_panel(source):
    columns = list(dict.fromkeys(KEY + CATEGORIES + ["year", "borough", "is_dst_repeated_hour"]
                                 + list(TARGETS.values())))
    panel = pd.read_parquet(source, columns=columns)
    panel = panel.loc[panel["is_dst_repeated_hour"].eq(0) & panel["year"].isin([2023, 2024])].copy()
    panel["datetime"] = pd.to_datetime(panel["datetime"])
    history = panel.set_index(KEY, verify_integrity=True)[list(TARGETS.values())]
    predictors = {target: [] for target in TARGETS.values()}

    for hours in LAG_HOURS:
        past_keys = pd.MultiIndex.from_arrays([
            panel["zone_id"], panel["datetime"] - pd.Timedelta(hours=hours),
        ])
        past = history.reindex(past_keys)
        for target in TARGETS.values():
            name = f"{target}_lag_{hours}"
            panel[name] = past[target].to_numpy()
            predictors[target].append(name)

    training = panel.loc[panel["year"].eq(2023)]
    weekly_scales = {
        target: (training[target] - training[lags[-1]]).abs().mean()
        for target, lags in predictors.items()
    }
    all_lags = [lag for lags in predictors.values() for lag in lags]
    matched = panel.dropna(subset=all_lags + list(TARGETS.values())).reset_index(drop=True)
    return matched, predictors, weekly_scales


def fit_preprocessing(train, lags):
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore")
    scaler = StandardScaler()
    encoder.fit(train[CATEGORIES])
    scaler.fit(train[lags])
    return encoder, scaler


def design_matrix(data, lags, encoder, scaler):
    categories = encoder.transform(data[CATEGORIES])
    numeric = sparse.csr_matrix(scaler.transform(data[lags]))
    return sparse.hstack([categories, numeric], format="csr")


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


def tune(train, target, lags):
    scores = []
    for start in pd.date_range("2023-07-01", "2023-11-01", freq="MS"):
        end = start + pd.offsets.MonthBegin(1)
        fit = train.loc[train["datetime"].lt(start)]
        valid = train.loc[train["datetime"].ge(start) & train["datetime"].lt(end)]
        if fit.empty or valid.empty:
            raise ValueError(f"Missing training or validation rows for {start:%Y-%m}.")
        preprocessing = fit_preprocessing(fit, lags)
        fit_matrix = design_matrix(fit, lags, *preprocessing)
        valid_matrix = design_matrix(valid, lags, *preprocessing)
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


def fit_and_score(train, test, target, lags, alpha):
    start = perf_counter()
    preprocessing = fit_preprocessing(train, lags)
    train_matrix = design_matrix(train, lags, *preprocessing)
    _, weights, intercept = next(fit_alphas(train_matrix, train[target].to_numpy(), [alpha]))
    fit_seconds = perf_counter() - start
    start = perf_counter()
    test_matrix = design_matrix(test, lags, *preprocessing)
    predictions = test_matrix @ weights + intercept
    prediction_seconds = perf_counter() - start
    residuals = test[target].to_numpy() - predictions
    mae, rmse = error_metrics(residuals)
    design_mb = (train_matrix.data.nbytes + train_matrix.indices.nbytes
                 + train_matrix.indptr.nbytes) / 1024**2
    return residuals, {
        "MAE": mae, "RMSE": rmse, "Training rows": len(train), "Test rows": len(test),
        "Nonzero coefficients": np.count_nonzero(weights), "Fit seconds": fit_seconds,
        "Prediction seconds": prediction_seconds, "Training matrix MiB": design_mb,
    }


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


def run(source, output):
    panel, predictors, weekly_scales = prepare_panel(source)
    train = panel.loc[panel["year"].eq(2023)]
    test = panel.loc[panel["year"].eq(2024)]
    if train.empty or test.empty:
        raise ValueError("The shared panel needs both 2023 and 2024 rows with all six lags.")
    results, all_folds, all_sweeps, all_slices, sizes = [], [], [], [], []

    for service, target in TARGETS.items():
        print(f"Tuning {service} Lasso on 2023 folds...", flush=True)
        own_lags = predictors[target]
        alpha, folds, sweep = tune(train, target, own_lags)
        all_folds.append(folds.assign(Target=service))
        all_sweeps.append(sweep.assign(Target=service))
        both_lags = [lag for group in predictors.values() for lag in group]
        for label, lags in [(f"{service} history only", own_lags), ("Yellow Taxi + HVFHV history", both_lags)]:
            residuals, score = fit_and_score(train, test, target, lags, alpha)
            weekly_scale = weekly_scales[target]
            results.append({"Target": service, "Inputs": label, "Alpha": alpha,
                            "Weekly MASE": score["MAE"] / weekly_scale if weekly_scale > 0 else np.nan,
                            **score})
            all_slices.append(subgroup_scores(train, test, target, residuals).assign(
                Target=service, Inputs=label,
            ))
            if lags == own_lags:
                sizes.append({"Target": service, "Training months": 12, **score})
                for months in [3, 6]:
                    cutoff = pd.Timestamp("2024-01-01") - pd.DateOffset(months=months)
                    recent = train.loc[train["datetime"].ge(cutoff)]
                    if not recent.empty:
                        _, recent_score = fit_and_score(recent, test, target, own_lags, alpha)
                        sizes.append({"Target": service, "Training months": months, **recent_score})

    output.mkdir(parents=True, exist_ok=True)
    test_scores = pd.DataFrame(results)
    test_scores.to_csv(output / "test_scores.csv", index=False)
    pd.concat(all_folds, ignore_index=True).to_csv(output / "validation_folds.csv", index=False)
    pd.concat(all_sweeps, ignore_index=True).to_csv(output / "alpha_sweep.csv", index=False)
    pd.concat(all_slices, ignore_index=True).to_csv(output / "test_slices.csv", index=False)
    pd.DataFrame(sizes).sort_values(["Target", "Training months"]).to_csv(
        output / "training_size.csv", index=False,
    )
    print(test_scores[["Target", "Inputs", "Alpha", "MAE", "RMSE", "Weekly MASE", "Test rows"]]
          .to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", nargs="?", default=PANEL_URL, help="Shared Parquet file or URL")
    parser.add_argument("--output", type=Path, default=Path("lasso_results"))
    args = parser.parse_args()
    run(args.panel, args.output)
