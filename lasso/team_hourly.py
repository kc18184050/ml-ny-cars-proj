"""Least-absolute-shrinkage regression on the team-hourly GitHub release."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoLars

from taxi_lasso import ALPHAS, compact_from_moments, error_metrics
from taxi_lasso import fit_preprocessing, measure_resources


CATEGORICAL = ["zone", "hour", "weekday"]
BOROUGHS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten_Island"]
KEYS = ["datetime", "datetime_utc", "zone_id"]
CHUNK_ROWS = 131072
TEAM_ALPHAS = (1e-8, 3e-8, 1e-7, 3e-7, 1e-6, *ALPHAS)
HISTORY_TRANSFORMS = ("raw", "log_lags", "log_lags_and_means")


def outcome(service):
    return f"log_{service}_pickups"


def prepared_columns(manifest):
    inputs = manifest["shared_features"] + [column for group in manifest["service_features"].values()
                                            for column in group]
    outcomes = [column for service in manifest["service_features"]
                for column in (f"{service}_pickups", outcome(service), f"weekly_naive_{outcome(service)}")]
    if set(inputs).intersection(KEYS + outcomes) or len(inputs) != len(set(inputs)):
        raise ValueError("The manifest has duplicate inputs or contains outcome columns in its features.")
    if set(manifest["labels"]) != {outcome(service) for service in manifest["service_features"]}:
        raise ValueError("The manifest targets do not match the declared services.")
    return KEYS + inputs + outcomes


def load_panel(directory, year, manifest, columns, reader):
    entry = manifest["files"][str(year)]
    filename = f"nyc_taxi_hourly_{year}.parquet"
    if entry["file"] != filename:
        raise ValueError(f"Expected {filename} in the team-hourly manifest.")
    path = directory / filename
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"{filename} does not match the release checksum.")
    panel = reader(path, columns=columns)
    if len(panel) != entry["rows"] or panel["zone_id"].nunique() != manifest["zones"]:
        raise ValueError(f"{filename} has an unexpected number of rows or zones.")
    if not panel["datetime"].dt.year.eq(year).all() or panel.duplicated(["datetime_utc", "zone_id"]).any():
        raise ValueError(f"{filename} has invalid years or duplicate UTC zone-hour keys.")
    for service in manifest["service_features"]:
        counts = panel[f"{service}_pickups"].to_numpy(dtype=np.float64)
        actual = panel[outcome(service)].to_numpy()
        np.testing.assert_allclose(actual, np.log1p(counts), rtol=3e-7, atol=1e-7, equal_nan=False)
    return panel


def transform(frame, numeric_columns, preprocessing):
    encoder, numeric = preprocessing
    return encoder.transform(frame[CATEGORICAL]), numeric.transform(frame[numeric_columns])


def transform_history(frame, service_features, history_transform):
    if history_transform == "raw":
        return frame
    columns = [
        column for features in service_features.values() for column in features
        if "_pickup_lag_" in column or (
            history_transform == "log_lags_and_means" and column.endswith(("_mean_3h", "_mean_24h"))
        )
    ]
    transformed = frame.copy(deep=False)
    for column in columns:
        values = frame[column].to_numpy(dtype=np.float64)
        if np.any(values < 0) or np.isinf(values).any():
            raise ValueError(f"{column} must contain nonnegative counts or missing values.")
        transformed[column] = np.log1p(values)
    return transformed


def from_blocks(design, response):
    categorical, numeric = design
    rows, categories = categorical.shape
    means = np.r_[np.asarray(categorical.mean(axis=0)).ravel(), numeric.mean(axis=0, dtype=np.float64)]
    gram_cc = (categorical.T @ categorical).toarray()
    gram_cn = np.zeros((categories, numeric.shape[1]))
    gram_nn = np.zeros((numeric.shape[1], numeric.shape[1]))
    cross_n = np.zeros(numeric.shape[1])
    for start in range(0, rows, CHUNK_ROWS):
        sl = slice(start, start + CHUNK_ROWS)
        n = numeric[sl].astype(np.float64, copy=False)
        gram_cn += categorical[sl].T @ n
        gram_nn += n.T @ n
        cross_n += n.T @ response[sl]
    gram = np.block([[gram_cc, gram_cn], [gram_cn.T, gram_nn]])
    target_mean = response.mean(dtype=np.float64)
    cross = np.r_[categorical.T @ response, cross_n] / rows - means * target_mean
    cov = gram / rows - np.outer(means, means)
    return compact_from_moments(cov, cross, means, target_mean)


def predict(design, weights, intercept):
    category, numeric = design
    n_category = category.shape[1]
    forecast = category @ weights[:n_category] + intercept
    for start in range(0, len(forecast), CHUNK_ROWS):
        sl = slice(start, start + CHUNK_ROWS)
        forecast[sl] += numeric[sl] @ weights[n_category:]
    return np.maximum(forecast, 0.0)


def dual_gap(design, response, weights, alpha):
    rows = len(response)
    residuals = response - design @ weights
    correlation = np.linalg.norm(design.T @ residuals, ord=np.inf) / rows
    factor = alpha / max(alpha, correlation)
    squared_error = residuals @ residuals / (2 * rows)
    dual = factor * (response @ residuals) / rows - factor**2 * squared_error
    return max(0.0, squared_error + alpha * np.abs(weights).sum() - dual)


def fit_path(design, response, means, target_mean, alphas):
    """Solve Lasso on the compact design with a dual-gap check."""
    gram = np.ascontiguousarray(design.T @ design)
    null_loss = response @ response / (2 * len(response))
    gap_limit = 1e-5 * max(1.0, null_loss)
    for alpha in alphas:
        model = LassoLars(alpha=alpha, fit_intercept=False, precompute=gram, max_iter=2000)
        model.fit(design, response)
        weights = model.coef_.reshape(-1).copy()
        if dual_gap(design, response, weights, alpha) > gap_limit:
            refine = Lasso(alpha=alpha, fit_intercept=False, precompute=gram, warm_start=True,
                           max_iter=500000, tol=1e-6, selection="random", random_state=2023)
            refine.coef_ = weights
            weights = refine.fit(design, response).coef_.copy()
        weights[np.abs(weights) < 1e-10] = 0
        gap = dual_gap(design, response, weights, alpha)
        if gap > gap_limit:
            raise RuntimeError(f"Lasso alpha={alpha:g} lacks a convergence certificate: gap={gap:.3g}.")
        yield alpha, weights, target_mean - means @ weights, gap, gap_limit


def tune_alpha(train, service, features, history_transform):
    target = outcome(service)
    numeric = [column for column in features if column not in CATEGORICAL]
    folds = []
    for start in pd.date_range("2023-07-01", "2023-11-01", freq="MS"):
        end = start + pd.offsets.MonthBegin()
        fit = train.loc[train["datetime"].lt(start)]
        validation = train.loc[train["datetime"].ge(start) & train["datetime"].lt(end)]
        print(f"{service} / {history_transform}: validating on {start:%Y-%m} ({len(validation):,} rows)",
              flush=True)
        pre = fit_preprocessing(fit, numeric, CATEGORICAL)
        compact = from_blocks(transform(fit, numeric, pre), fit[target].to_numpy())
        validation_design = transform(validation, numeric, pre)
        actual = validation[target].to_numpy()
        for alpha, weights, intercept, gap, gap_limit in fit_path(*compact, TEAM_ALPHAS):
            mae, rmse = error_metrics(actual - predict(validation_design, weights, intercept))
            folds.append({"service": service, "history_transform": history_transform,
                          "validation_month": start.strftime("%Y-%m"), "alpha": alpha,
                          "mae_log": mae, "rmse_log": rmse, "nonzero": np.count_nonzero(weights),
                          "train_rows": len(fit), "validation_rows": len(validation), "solver_dual_gap": gap,
                          "solver_gap_limit": gap_limit})
    table = pd.DataFrame(folds)
    summary = table.groupby(["service", "history_transform", "alpha"], as_index=False).agg(
        mean_mae_log=("mae_log", "mean"), mean_rmse_log=("rmse_log", "mean"), mean_nonzero=("nonzero", "mean")
    ).sort_values(["mean_mae_log", "alpha"], ascending=[True, False])
    return table, summary


def tune_history(train, shared, own):
    folds, sweeps = [], []
    for history_transform in HISTORY_TRANSFORMS:
        panel = transform_history(train, own, history_transform)
        for service, features in own.items():
            fold, sweep = tune_alpha(panel, service, shared + features, history_transform)
            folds.append(fold)
            sweeps.append(sweep)
        del panel
    validation = pd.concat(folds, ignore_index=True)
    sweep = pd.concat(sweeps, ignore_index=True)
    best = sweep.sort_values(["mean_mae_log", "alpha"], ascending=[True, False])
    preprocessing = best.drop_duplicates(["service", "history_transform"]).copy()
    # Compare the two log transforms. Keep the raw-count version as an ablation.
    selected = preprocessing.loc[preprocessing["history_transform"].ne("raw")].drop_duplicates("service")
    chosen = selected.set_index("service")[["history_transform", "alpha"]]
    preprocessing["selected"] = preprocessing.index.isin(selected.index)
    preprocessing["alpha_at_lower_grid_edge"] = preprocessing["alpha"].eq(min(TEAM_ALPHAS))
    return validation, sweep, preprocessing, chosen


def fit_score(train, test, service, features, alpha, scale):
    numeric = [column for column in features if column not in CATEGORICAL]
    target = outcome(service)
    with measure_resources() as fitting:
        pre = fit_preprocessing(train, numeric, CATEGORICAL)
        design = transform(train, numeric, pre)
        category, dense = design
        matrix_mib = (category.data.nbytes + category.indices.nbytes + category.indptr.nbytes
                      + dense.nbytes) / 1024**2
        compact = from_blocks(design, train[target].to_numpy())
        _, weights, intercept, gap, gap_limit = next(fit_path(*compact, [alpha]))
        del design, category, dense
    with measure_resources() as predicting:
        forecast = predict(transform(test, numeric, pre), weights, intercept)
    actual = test[target].to_numpy()
    errors = actual - forecast
    mae, rmse = error_metrics(errors)
    coefficients = pd.DataFrame({"feature": ["Intercept", *pre[0].get_feature_names_out(), *numeric],
                                 "coefficient": [intercept, *weights]})
    scores = {"alpha": alpha, "mae_log": mae, "rmse_log": rmse, "mase_weekly_log": mae / scale,
              "mae_pickups": np.abs(test[f"{service}_pickups"].to_numpy() - np.expm1(forecast)).mean(),
              "mase_2023_denominator_log": scale, "train_rows": len(train), "predict_rows": len(test),
              "fit_seconds": fitting["seconds"], "predict_seconds": predicting["seconds"],
              "train_matrix_mib": matrix_mib, "fit_peak_rss_mib": fitting["peak MiB"],
              "predict_peak_rss_mib": predicting["peak MiB"], "nonzero": np.count_nonzero(weights),
              "solver_dual_gap": gap, "solver_gap_limit": gap_limit}
    return scores, errors, coefficients


def group_scores(test, errors, counts, thresholds, scale):
    low, medium, busy = thresholds
    borough = np.select([test[column].eq(1) for column in BOROUGHS], BOROUGHS, default="Other")
    demand = np.select([counts == 0, counts <= low, counts <= medium], ["zero", "low", "medium"], default="high")
    groups = {"borough": borough, "hour": test["hour"].to_numpy(),
              "demand": demand, "busy": counts >= busy}
    results = []
    for name, labels in groups.items():
        for level, values in pd.Series(errors).groupby(labels):
            mae, rmse = error_metrics(values.to_numpy())
            results.append({"group": name, "level": level, "rows": len(values),
                            "mae_log": mae, "rmse_log": rmse, "mase_weekly_log": mae / scale})
    return pd.DataFrame(results)


def weekly_audit(train, test, service, metrics):
    target = outcome(service)
    weekly = f"weekly_naive_{target}"
    same_year = train["datetime"].ge("2023-01-08")
    scale = metrics["mase_2023_denominator_log"]
    observed = np.abs(train.loc[same_year, target] - train.loc[same_year, weekly]).mean()
    np.testing.assert_allclose(observed, scale, rtol=5e-7, atol=0)
    residuals = test[target] - test[weekly]
    available = int(residuals.notna().sum())
    if available != metrics["weekly_naive_2024_available_rows"]:
        raise ValueError(f"Weekly baseline row count differs from the manifest for {service}.")
    baseline_mae = residuals.abs().mean()
    np.testing.assert_allclose(baseline_mae, metrics["weekly_naive_2024_mae_log"], rtol=5e-7, atol=0)
    return {"service": service, "mase_2023_denominator_log": scale,
            "weekly_naive_2024_mae_log": baseline_mae, "weekly_naive_2024_available_rows": available}


def update_rf_comparison(scores, path):
    keys = ["service", "features", "predict_rows"]
    metrics = ["mae_log", "rmse_log", "mase_weekly_log"]
    reference = pd.read_csv(path)
    reference = reference.loc[reference["model"].eq("Random Forest"), ["model", *keys, *metrics]]
    if set(reference[keys].itertuples(index=False, name=None)) != set(
        scores[keys].itertuples(index=False, name=None)
    ) or reference.duplicated(keys).any():
        raise ValueError("The bundled Random Forest rows do not match the Lasso test settings.")
    lasso = scores[keys + metrics].assign(model="Lasso")
    comparison = pd.concat([reference, lasso], ignore_index=True, sort=False)
    comparison[["model", *keys[:2], *metrics, keys[-1]]].sort_values(
        ["service", "features", "model"]
    ).to_csv(path, index=False)


def run(data_dir, output_dir, reader=pd.read_parquet):
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest["release_tag"] != "team-hourly":
        raise ValueError("Expected the team-hourly release manifest.")
    columns = prepared_columns(manifest)
    shared = manifest["shared_features"]
    own = manifest["service_features"]
    both = shared + [column for group in own.values() for column in group]
    train = load_panel(data_dir, 2023, manifest, columns, reader)
    validation, sweep, preprocessing, chosen = tune_history(train, shared, own)
    print(f"2023 validation choices:\n{chosen.to_string()}", flush=True)
    test = load_panel(data_dir, 2024, manifest, columns, reader)
    baseline, scores, subgroups, coefficients, sizes = [], [], [], [], []
    for service, predictors in own.items():
        audit = weekly_audit(train, test, service, manifest["metrics"][service])
        baseline.append(audit)
        scale = audit["mase_2023_denominator_log"]
        history_transform, alpha = chosen.loc[service, ["history_transform", "alpha"]]
        model_train = transform_history(train, own, history_transform)
        model_test = transform_history(test, own, history_transform)
        history = train[f"{service}_pickups"].to_numpy()
        thresholds = np.quantile(history[history > 0], [1 / 3, 2 / 3, 0.95], method="higher")
        counts = test[f"{service}_pickups"].to_numpy()
        for variant, features in (("own_service", shared + predictors), ("both_services", both)):
            print(f"Testing {service} / {variant} on {len(test):,} team rows", flush=True)
            score, errors, weights = fit_score(model_train, model_test, service, features, alpha, scale)
            label = {"service": service, "features": variant, "history_transform": history_transform}
            score = {**label, **score, "test_weekly_naive_mae_log": audit["weekly_naive_2024_mae_log"]}
            scores.append(score)
            subgroups.append(group_scores(test, errors, counts, thresholds, scale).assign(**label))
            coefficients.append(weights.assign(**label))
            if variant == "both_services":
                sizes.append({**score, "train_months": 12})
        for months in (3, 6):
            print(f"Benchmarking {service} with {months} training months", flush=True)
            start = pd.Timestamp("2024-01-01") - pd.DateOffset(months=months)
            subset = model_train.loc[model_train["datetime"].ge(start)]
            score, _, _ = fit_score(subset, model_test, service, both, alpha, scale)
            sizes.append({"service": service, "features": "both_services", "train_months": months,
                          "history_transform": history_transform, **score})
        del model_train, model_test, subset

    tables = {"test_scores": pd.DataFrame(scores),
              "validation_folds": validation, "alpha_sweep": sweep,
              "preprocessing_validation": preprocessing,
              "test_slices": pd.concat(subgroups, ignore_index=True), "weekly_baseline": pd.DataFrame(baseline),
              "coefficients": pd.concat(coefficients, ignore_index=True),
              "training_size": pd.DataFrame(sizes).sort_values(["service", "train_months"])}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    comparison_path = output_dir / "comparison_with_rf.csv"
    if comparison_path.is_file():
        update_rf_comparison(tables["test_scores"], comparison_path)
    print(tables["test_scores"][["service", "features", "alpha", "mae_log", "rmse_log", "mase_weekly_log"]]
          .to_string(index=False), flush=True)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("team_hourly_results"))
    args = parser.parse_args()
    run(args.data_dir, args.output)
