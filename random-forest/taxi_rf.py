"""Forecast hourly NYC taxi demand using only RandomForestRegressor."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import shutil
from threading import Event, Thread
from time import perf_counter, sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
import psutil
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestRegressor

TZ = "America/New_York"
WARMUP_START = "2022-12-01"
TRAIN_START = "2023-01-01"
TEST_START = "2024-01-01"
TEST_END = "2025-01-01"
LAGS = (1, 2, 3, 24, 168)
BOROUGHS = ("Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island")
SERVICES = {
    "yellow": ("tpep_pickup_datetime", "tpep_dropoff_datetime"),
    "fhvhv": ("pickup_datetime", "dropoff_datetime"),
}
TRIP_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/"
ZONE_URL = (
    "https://data.cityofnewyork.us/api/geospatial/d3c5-ddgc"
    "?method=export&format=GeoJSON"
)
WEATHER_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urlencode(
    {
        "station": ["NYC", "LGA", "JFK"],
        "data": ["tmpf", "p01i", "wxcodes"],
        "sts": "2022-12-01T00:00:00Z",
        "ets": "2025-01-02T00:00:00Z",
        "report_type": "3",
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "missing": "empty",
    },
    doseq=True,
)

MIB = 1024 ** 2
NS_PER_HOUR = 3_600_000_000_000


@dataclass
class Timeline:
    local: pd.DatetimeIndex
    utc: pd.DatetimeIndex
    local_slots: np.ndarray
    valid: np.ndarray

    @classmethod
    def build(cls):
        local_grid = pd.date_range(WARMUP_START, TEST_END, freq="h", inclusive="left")
        utc = pd.date_range(
            pd.Timestamp(WARMUP_START, tz=TZ),
            pd.Timestamp(TEST_END, tz=TZ),
            freq="h", inclusive="left",
        ).tz_convert("UTC")
        unique_hours = local_grid.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
        slots = utc.get_indexer(unique_hours.tz_convert("UTC"))
        local = utc.tz_convert(TZ).tz_localize(None)
        return cls(local, utc, slots, ~local.duplicated(keep=False))

    def trip_hours(self, timestamp_ns):
        origin = pd.Timestamp(WARMUP_START).value // NS_PER_HOUR
        offsets = timestamp_ns // NS_PER_HOUR - origin
        result = np.full(len(offsets), -1, dtype=np.int32)
        in_range = (offsets >= 0) & (offsets < len(self.local_slots))
        result[in_range] = self.local_slots[offsets[in_range]]
        return result

    def weekly_slots(self):
        past = self.local - pd.Timedelta(days=7)
        origin = pd.Timestamp(WARMUP_START).value // NS_PER_HOUR
        offset = past.to_numpy(dtype="datetime64[h]").astype("int64") - origin
        result = np.full(len(offset), -1, dtype=np.int32)
        valid = (offset >= 0) & (offset < len(self.local_slots))
        result[valid] = self.local_slots[offset[valid]]
        return result


def get_file(path, url, offline):
    if path.is_file():
        return path
    if offline:
        raise FileNotFoundError(f"Missing input in offline mode: {path}")
    temporary = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "NYC-TLC-course-project/1.0"})
            with urlopen(request, timeout=120) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out, length=2 ** 20)
            temporary.replace(path)
            return path
        except OSError as error:
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(f"Could not download {path.name}: {error}") from error
            sleep(2 ** attempt)


def zone_features(data_dir, offline):
    shapefile = data_dir / "taxi_zones" / "taxi_zones.shp"
    if shapefile.is_file():
        import geopandas as gpd

        zones = gpd.read_file(shapefile)
        if zones.crs is None:
            raise ValueError(f"Missing coordinate system. Keep {shapefile.with_suffix('.prj')} beside the map.")
        # Use the same longitude/latitude system for both map formats.
        return zones.to_crs(epsg=4326).__geo_interface__["features"]

    geojson = get_file(data_dir / "taxi_zones.geojson", ZONE_URL, offline)
    with geojson.open(encoding="utf-8") as source:
        return json.load(source)["features"]


def read_zones(features):
    rows = []
    for feature in features:
        props = {name.lower(): value for name, value in feature["properties"].items()}
        borough = props["borough"]
        if borough not in BOROUGHS or feature["geometry"] is None:
            continue
        geometry = feature["geometry"]
        polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
        coordinates = np.concatenate([polygon[0] for polygon in polygons])
        lon, lat = (coordinates.min(axis=0) + coordinates.max(axis=0))[:2] / 2
        zone_col = "location_id" if "location_id" in props else "locationid"
        rows.append((int(props[zone_col]), borough, lon, lat))
    zones = pd.DataFrame(rows, columns=["zone", "borough", "longitude", "latitude"])
    if len(zones) < 6 or zones["zone"].duplicated().any():
        raise ValueError("Expected unique NYC TLC zones with geometry.")
    return zones.sort_values("zone").reset_index(drop=True)


def nearest_zones(zones):
    points = zones[["longitude", "latitude"]].to_numpy(copy=True)
    points[:, 0] *= np.cos(np.deg2rad(points[:, 1].mean()))
    distance_squared = ((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(distance_squared, np.inf)
    return np.argsort(distance_squared, axis=1, kind="stable")[:, :5]


def read_weather(path, timeline):
    reports = pd.read_csv(path, comment="#")
    reports["valid"] = pd.to_datetime(reports["valid"], utc=True)
    for name in ("tmpf", "p01i"):
        reports[name] = pd.to_numeric(reports[name], errors="coerce")
    active_weather = reports["wxcodes"].fillna("").str.contains(
        r"RA|DZ|SN|SG|PL|GR|GS|UP", regex=True
    )
    # A routine weather report can indicate wet conditions even without a gauge total.
    reports["wet"] = np.where(
        reports["tmpf"].notna() | reports["p01i"].notna() | active_weather,
        active_weather | (reports["p01i"] > 0), np.nan,
    )
    features = {}
    reports = reports.sort_values("valid")
    for raw, name in [
        ("tmpf", "temperature_f"), ("p01i", "precipitation_in"), ("wet", "wet_last_hour"),
    ]:
        hourly = pd.Series(np.nan, index=timeline.utc, dtype="float32")
        for station in ("NYC", "LGA", "JFK"):
            values = reports.loc[reports["station"].eq(station), ["valid", raw]].dropna()
            # Hour t sees reports in [t-1h, t), even for reports stamped on the hour.
            report_hour = values["valid"].dt.floor("h") + pd.Timedelta(hours=1)
            values = values.groupby(report_hour)[raw].last()
            hourly = hourly.fillna(values.reindex(timeline.utc))
        if not hourly.notna().any():
            raise ValueError(f"IEM data have no usable {name} observations.")
        features[name] = hourly.to_numpy(dtype=np.float32)
    return features


def add_bins(output, indices, weights=None):
    if len(indices):
        offset = indices.min()
        counts = np.bincount(indices - offset, weights=weights)
        output[offset:offset + len(counts)] += counts.astype(output.dtype, copy=False)


def zone_indices(lookup, ids):
    indices = np.full(len(ids), -1, dtype=np.int16)
    valid = np.isfinite(ids) & (ids >= 0) & (ids < len(lookup))
    indices[valid] = lookup[ids[valid].astype(np.int32)]
    return indices


def trip_columns(table, columns):
    pickup, dropoff, pickup_zone, dropoff_zone = (
        table.column(name).to_numpy(zero_copy_only=False) for name in columns
    )
    return (
        pickup.astype("datetime64[ns]").view("int64"),
        dropoff.astype("datetime64[ns]").view("int64"),
        pickup_zone, dropoff_zone,
    )


def aggregate_trips(cache, offline, service, zones, timeline):
    n_zones = len(zones)
    shape = (len(timeline.utc), n_zones)
    lookup = np.full(zones["zone"].max() + 1, -1, dtype=np.int16)
    lookup[zones["zone"]] = np.arange(n_zones)

    pickups = np.zeros(np.prod(shape), dtype=np.int32)
    dropoffs = np.zeros_like(pickups)
    duration_sum = np.zeros(len(pickups), dtype=np.float64)

    pickup_name, dropoff_name = SERVICES[service]
    months = pd.date_range(WARMUP_START, TEST_END, freq="MS", inclusive="left")
    for start in months:
        file_name = f"{service}_tripdata_{start:%Y-%m}.parquet"
        path = get_file(cache / file_name, TRIP_URL + file_name, offline)
        start_ns, end_ns = start.value, (start + pd.offsets.MonthBegin()).value
        print(f"Aggregating {file_name}", flush=True)
        file = pq.ParquetFile(path)
        needed = [pickup_name, dropoff_name, "PULocationID", "DOLocationID"]
        # Match case without changing the zone or time fields used for modeling.
        by_lower = {name.lower(): name for name in file.schema_arrow.names}
        columns = [by_lower[name.lower()] for name in needed]
        for batch in file.iter_batches(batch_size=500_000, columns=columns):
            pick_ns, drop_ns, pu, do = trip_columns(batch, columns)
            in_month = (pick_ns >= start_ns) & (pick_ns < end_ns)
            pick_ns, drop_ns = pick_ns[in_month], drop_ns[in_month]
            start_hour, end_hour = timeline.trip_hours(pick_ns), timeline.trip_hours(drop_ns)
            pu_index = zone_indices(lookup, pu[in_month])
            do_index = zone_indices(lookup, do[in_month])

            valid = (start_hour >= 0) & (pu_index >= 0)
            add_bins(pickups, start_hour[valid] * n_zones + pu_index[valid])

            # Use elapsed time in UTC, and attach durations only to completed trips.
            duration = (
                (end_hour - start_hour) * 60.0
                + ((drop_ns % NS_PER_HOUR) - (pick_ns % NS_PER_HOUR)) / 60_000_000_000
            )
            valid = (
                (start_hour >= 0) & (end_hour >= 0) & (do_index >= 0)
                & (duration >= 1) & (duration <= 180)
            )
            arrival = end_hour[valid] * n_zones + do_index[valid]
            add_bins(dropoffs, arrival)
            add_bins(duration_sum, arrival, duration[valid])

    counts = pickups.reshape(shape).astype(np.float32)
    arrivals = dropoffs.reshape(shape).astype(np.float32)
    minutes = duration_sum.reshape(shape).astype(np.float32)
    for array in (counts, arrivals, minutes):
        array[~timeline.valid] = np.nan
    return counts, arrivals, minutes


def get_aggregate(cache, offline, service, zones, timeline):
    monthly_files = [
        cache / f"{service}_tripdata_{month:%Y-%m}.parquet"
        for month in pd.date_range(WARMUP_START, TEST_END, freq="MS", inclusive="left")
    ]
    filename = cache / f"{service}_hourly_v1.npz"
    if filename.is_file() and all(
        not raw.exists() or raw.stat().st_mtime_ns <= filename.stat().st_mtime_ns
        for raw in monthly_files
    ):
        with np.load(filename) as data:
            if np.array_equal(data["zone_ids"], zones["zone"].to_numpy()):
                return data["counts"], data["arrivals"], data["minutes"]
    counts, arrivals, minutes = aggregate_trips(cache, offline, service, zones, timeline)
    temporary = filename.with_suffix(".part.npz")
    np.savez_compressed(
        temporary, counts=counts, arrivals=arrivals, minutes=minutes, zone_ids=zones["zone"]
    )
    temporary.replace(filename)
    return counts, arrivals, minutes


def lag(values, hours):
    result = np.full_like(values, np.nan)
    result[hours:] = values[:-hours]
    return result


def frame(timeline, zones, weather, service_data):
    calendar = timeline.local
    years = range(calendar.min().year, calendar.max().year + 1)
    holidays = USFederalHolidayCalendar().holidays(calendar[0].normalize(), calendar[-1])
    fixed_dates = pd.DatetimeIndex([
        f"{year}-{day}" for year in years for day in ("01-01", "06-19", "07-04", "11-11", "12-25")
    ])
    time_features = {
        "hour": calendar.hour,
        "weekday": calendar.dayofweek,
        "month": calendar.month,
        "holiday": calendar.normalize().isin(holidays.union(fixed_dates)),
        **weather,
    }
    zone_features = {
        "zone": zones["zone"],
        "longitude": zones["longitude"],
        "latitude": zones["latitude"],
    }
    for borough in BOROUGHS:
        zone_features[borough.replace(" ", "_")] = zones["borough"].eq(borough)

    feature_names = [*time_features, *zone_features]
    group_features = [*(f"pickup_lag_{h}" for h in LAGS),
                      "mean_3h", "mean_24h", "trend_1_vs_24h",
                      "nearby_pickups_1h", "dropoffs_1h", "duration_3h"]
    service_columns = {}
    for service in service_data:
        service_columns[service] = [
            len(feature_names) + offset for offset in range(len(group_features))
        ]
        feature_names.extend(f"{service}_{name}" for name in group_features)
    shape = (len(calendar), len(zones))
    features = np.empty((*shape, len(feature_names)), dtype=np.float32)
    col = 0
    for values in time_features.values():
        features[:, :, col] = np.asarray(values)[:, None]
        col += 1
    for values in zone_features.values():
        features[:, :, col] = np.asarray(values)[None, :]
        col += 1

    neighbors = nearest_zones(zones)
    for counts, arrivals, minutes in service_data.values():
        for hours in LAGS:
            features[:, :, col] = lag(counts, hours)
            col += 1
        history = pd.DataFrame(lag(counts, 1))
        short = history.rolling(3, min_periods=2).mean().to_numpy()
        daily = history.rolling(24, min_periods=22).mean().to_numpy()
        nearby = lag(counts[:, neighbors].sum(axis=2), 1)
        recent_arrivals = pd.DataFrame(lag(arrivals, 1)).rolling(3, min_periods=2).sum().to_numpy()
        recent_minutes = pd.DataFrame(lag(minutes, 1)).rolling(3, min_periods=2).sum().to_numpy()
        duration = np.divide(
            recent_minutes, recent_arrivals, out=np.full(shape, np.nan),
            where=recent_arrivals > 0,
        )
        for values in (short, daily, history.to_numpy() - daily, nearby, lag(arrivals, 1), duration):
            features[:, :, col] = values
            col += 1
    assert col == len(feature_names)
    shared_columns = list(range(len(time_features) + len(zone_features)))
    return features.reshape(-1, len(feature_names)), shared_columns, service_columns


def select_rows(timeline, n_zones, start, end):
    eligible = (
        (timeline.local >= pd.Timestamp(start))
        & (timeline.local < pd.Timestamp(end))
        & timeline.valid
    )
    return np.flatnonzero(np.repeat(eligible, n_zones))


class MemoryPeak:
    """Sample process RSS during fit and predict, including native libraries."""

    def __enter__(self):
        self.process = psutil.Process()
        self.before = self.process.memory_info().rss
        self.peak = self.before
        self.stop = Event()
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while not self.stop.wait(0.02):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *_):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()


def fit_predict(x, y, train, predict, columns, settings, args):
    train_x = x[np.ix_(train, columns)]
    predict_x = x[np.ix_(predict, columns)]
    model = RandomForestRegressor(
        n_estimators=args.trees, max_features=0.7,
        bootstrap=True, max_samples=min(args.rows_per_tree, len(train)),
        random_state=4525, n_jobs=args.jobs, **settings,
    )
    with MemoryPeak() as fit_memory:
        start = perf_counter()
        model.fit(train_x, y[train])
        fit_seconds = perf_counter() - start
    with MemoryPeak() as predict_memory:
        start = perf_counter()
        forecast = model.predict(predict_x)
        predict_seconds = perf_counter() - start
    stats = {
        "train_rows": len(train), "predict_rows": len(predict),
        "bootstrap_rows_per_tree": model.max_samples,
        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "train_matrix_mib": train_x.nbytes / MIB,
        "predict_matrix_mib": predict_x.nbytes / MIB,
        "fit_peak_rss_mib": fit_memory.peak / MIB,
        "fit_rss_increase_mib": (fit_memory.peak - fit_memory.before) / MIB,
        "predict_peak_rss_mib": predict_memory.peak / MIB,
        "predict_rss_increase_mib": (predict_memory.peak - predict_memory.before) / MIB,
        "tree_arrays_mib": sum(
            node.nbytes
            for estimator in model.estimators_
            for node in (estimator.tree_.__getstate__()["nodes"], estimator.tree_.value)
        ) / MIB,
    }
    return forecast, stats


def errors(actual, forecast, seasonal, scale):
    difference = actual - forecast
    mae = np.abs(difference).mean()
    return {
        "mae_log": mae, "rmse_log": np.sqrt(np.square(difference).mean()),
        "mase_weekly_log": mae / scale if scale > 0 else np.nan,
        "mae_pickups": np.abs(np.expm1(actual) - np.expm1(forecast)).mean(),
        "test_weekly_naive_mae_log": np.nanmean(np.abs(actual - seasonal))
        if np.isfinite(seasonal).any() else np.nan,
    }


def tune(x, y, columns, folds, service, args):
    trials = [{"max_depth": 14, "min_samples_leaf": 30},
              {"max_depth": 18, "min_samples_leaf": 12}]
    scores = []
    for settings in trials:
        for month, train, valid in folds:
            print(f"Validation {service} {month} {settings}", flush=True)
            forecast, _ = fit_predict(x, y, train, valid, columns, settings, args)
            error = y[valid] - forecast
            scores.append({
                "service": service, "validation_month": month, **settings,
                "train_rows": len(train), "validation_rows": len(valid),
                "mae_log": np.abs(error).mean(),
                "rmse_log": np.sqrt(np.mean(error ** 2)),
            })
    cv = pd.DataFrame(scores)
    rank = cv.groupby(list(trials[0]))["mae_log"].mean().sort_values(kind="stable")
    best = dict(zip(trials[0], map(int, rank.index[0])))
    return best, cv


def analyze_groups(y, pred, seasonal, scale, rows, timeline, zones, quantiles):
    time_index, zone_index = np.divmod(rows, len(zones))
    count = np.rint(np.expm1(y)).astype(np.int32)
    group_labels = {
        "borough": zones["borough"].to_numpy()[zone_index],
        "hour": timeline.local.hour[time_index].to_numpy(),
        "demand_level": np.select(
            [count == 0, count <= quantiles[0], count <= quantiles[1]],
            ["zero", "low", "medium"], default="high",
        ),
        "unusually_busy": np.where(count >= quantiles[2], "yes", "no"),
    }
    groups = []
    for dimension, labels in group_labels.items():
        for label in np.unique(labels):
            mask = labels == label
            groups.append({
                "group": dimension, "level": label, "n": int(mask.sum()),
                **errors(y[mask], pred[mask], seasonal[mask], scale),
            })
    return groups


def evaluate(timeline, zones, services, features, common, unique, args):
    n_zones = len(zones)
    train = select_rows(timeline, n_zones, TRAIN_START, TEST_START)
    test = select_rows(timeline, n_zones, TEST_START, TEST_END)
    folds = []
    for month in pd.date_range("2023-07-01", "2023-11-01", freq="MS"):
        folds.append((
            month.strftime("%Y-%m"),
            select_rows(timeline, n_zones, TRAIN_START, month),
            select_rows(timeline, n_zones, month, month + pd.offsets.MonthBegin()),
        ))
    previous = timeline.weekly_slots()
    comparisons, subgroups, scaling, validations, details = [], [], [], [], []
    for service, (counts, _, _) in services.items():
        y = np.log1p(counts).reshape(-1)
        weekly_counts = counts[np.maximum(previous, 0)].copy()
        weekly_counts[previous < 0] = np.nan
        weekly = np.log1p(weekly_counts).reshape(-1)
        # For MASE, both observations in the weekly comparison must be in training.
        train_only = select_rows(timeline, n_zones, "2023-01-08", TEST_START)
        scale = float(np.nanmean(np.abs(y[train_only] - weekly[train_only])))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"No valid positive weekly MASE scale for {service}.")
        positive = counts.reshape(-1)[train]
        positive = positive[positive > 0]
        thresholds = np.quantile(positive, [1 / 3, 2 / 3, 0.95], method="higher")
        details.append({
            "service": service, "weekly_mase_denominator_log": scale,
            "positive_demand_low_max": int(thresholds[0]),
            "positive_demand_medium_max": int(thresholds[1]),
            "unusually_busy_min_pickups": int(thresholds[2]),
            "same_zone_hour_pickup_correlation_2023": float(np.corrcoef(
                services["yellow"][0].reshape(-1)[train],
                services["fhvhv"][0].reshape(-1)[train],
            )[0, 1]),
        })

        single = common + unique[service]
        both = common + [column for columns in unique.values() for column in columns]
        settings, cv = tune(features, y, single, folds, service, args)
        validations.append(cv)
        for variant, columns in (("own_service", single), ("both_services", both)):
            print(f"Testing {service} / {variant} on 2024", flush=True)
            forecast, resources = fit_predict(features, y, train, test, columns, settings, args)
            prefix = {"service": service, "features": variant}
            score = errors(y[test], forecast, weekly[test], scale)
            comparisons.append({**prefix, **settings, **score, **resources})
            subgroups.extend(
                {**prefix, **group} for group in analyze_groups(
                    y[test], forecast, weekly[test], scale, test, timeline, zones, thresholds
                )
            )
            if variant == "both_services":
                scaling.append({**prefix, "train_months": 12, **score, **resources})

        for months in (3, 6):
            print(f"Benchmarking {service} with {months} training months", flush=True)
            start = pd.Timestamp(TEST_START) - pd.DateOffset(months=months)
            subset = select_rows(timeline, n_zones, start, TEST_START)
            forecast, resources = fit_predict(features, y, subset, test, both, settings, args)
            scaling.append({
                "service": service, "features": "both_services", "train_months": months,
                **errors(y[test], forecast, weekly[test], scale), **resources,
            })
    return {
        "validation": pd.concat(validations, ignore_index=True),
        "test_scores": pd.DataFrame(comparisons),
        "test_groups": pd.DataFrame(subgroups),
        "training_size": pd.DataFrame(scaling).sort_values(["service", "train_months"]),
        "definitions": pd.DataFrame(details),
    }


def write_results(output, tables):
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    test = tables["test_scores"]
    groups = tables["test_groups"]
    lines = [
        "# NYC taxi demand forecasting with random forests", "",
        "The target is log(1 + hourly pickups) for each NYC taxi zone.",
        "Models use 2023 training data and 2024 test data.", "",
        "## Held-out results", "",
        "| Target | Inputs | MAE (log) | RMSE (log) | Weekly MASE | MAE (pickups) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in test.itertuples():
        lines.append(
            f"| {item.service} | {item.features} | {item.mae_log:.4f} | "
            f"{item.rmse_log:.4f} | {item.mase_weekly_log:.4f} | {item.mae_pickups:.2f} |"
        )
    lines.extend(["", "## Cross-service features and busy hours", ""])
    for service, scores in test.groupby("service", sort=False):
        scores = scores.set_index("features")
        change = scores.loc["both_services", "mae_log"] - scores.loc["own_service", "mae_log"]
        direction = "lower" if change < 0 else "higher" if change > 0 else "equal"
        lines.append(
            f"- For {service}, adding lagged data from the other service gives "
            f"{direction} test MAE (combined minus own-service MAE = {change:+.4f})."
        )
        for variant in scores.index:
            busy = groups[
                groups["service"].eq(service) & groups["features"].eq(variant)
                & groups["group"].eq("unusually_busy") & groups["level"].eq("yes")
            ]
            if not busy.empty:
                item = busy.iloc[0]
                lines.append(
                    f"- {service}, {variant}, busy zone-hours: MAE = "
                    f"{item['mae_log']:.4f} on the log scale ({int(item['n']):,} rows)."
                )
    lines.extend([
        "", "See test_groups.csv for borough, hour, and demand-level errors.",
        "See training_size.csv for accuracy, fit time, prediction time, and memory by training size.",
        "See definitions.csv for the training thresholds and the descriptive service correlation.",
        "The correlation is contemporaneous and does not establish incremental forecast value.",
    ])
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--offline", action="store_true", help="Use existing local input files.")
    parser.add_argument("--trees", type=int, default=48)
    parser.add_argument("--rows-per-tree", type=int, default=100_000)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if min(args.trees, args.rows_per_tree, args.jobs) < 1:
        parser.error("--trees, --rows-per-tree and --jobs must be positive")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    timeline = Timeline.build()
    zones = read_zones(zone_features(args.data_dir, args.offline))
    weather = read_weather(
        get_file(args.data_dir / "weather_asos.csv", WEATHER_URL, args.offline), timeline
    )
    services = {
        service: get_aggregate(args.data_dir, args.offline, service, zones, timeline)
        for service in SERVICES
    }
    features, shared, separate = frame(timeline, zones, weather, services)
    tables = evaluate(timeline, zones, services, features, shared, separate, args)
    write_results(args.output_dir, tables)
    print(f"Results written to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
