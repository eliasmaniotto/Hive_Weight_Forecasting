"""Create the four-hour oracle-weather inputs for XGB, TE and TFT.

Run after 04_Model_Inputs/01_Create_Period_Datasets.py. This single script
contains all calculations; it imports no other project scripts.

What it does (see create_datasets, just below the settings):
  1. read the saved train/validation/test splits and check them;
  2. take the realized ERA5 weather at t+1, ..., t+4 of every forecast origin;
  3. summarize it in five numbers per origin (mean temperature and dew point,
     total rain and solar radiation, pressure change);
  4. append these to the tabular data; for XGB also add three future weather
     indicators, with the thresholds already fitted on each training window;
  5. describe the features in two small JSON files.

Historical inputs, targets and splits stay unchanged. The two oracle datasets
already exist: the script recomputes them, checks that they equal the saved
files, and keeps the saved files. It writes a dataset only if it is missing.
The bookkeeping for this (hashes, and old Windows paths in the saved
manifests) is at the end of the file.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
import platform

import numpy as np
import pandas as pd


# ============================================================
# Paths, columns and feature definitions
# ============================================================
ROOT = Path(__file__).resolve().parents[1]
KEYS = ["hive_id", "ts_hour"]
COORDS = ["latitude", "longitude"]
TARGET = "y_delta_w_sum_h4_central_9_15_until19"
WINDOWS = ("early", "mid", "late")
SPLITS = ("train", "validation", "test")
EXPERIMENT = "oracle_weather_t_plus_1_to_4_v1"
XGB_EXPERIMENT = "oracle_weather_tabular_indicators_v2"
FUTURE = [
    "oracle_temp_c_mean_next4h", "oracle_rain_mm_sum_next4h",
    "oracle_solar_wm2_sum_next4h", "oracle_dewpoint_c_mean_next4h",
    "oracle_pressure_change_next4h",
]
INDICATORS = [
    "oracle_weather_dry_regime_next4h",
    "oracle_weather_solar_good_range_regime_next4h",
    "oracle_weather_temp_good_range_regime_next4h",
]
# ERA5 source column, multiplier and offset: identical units to historical HW.
CONVERSIONS = {
    "temp_c": ("temperature2meter_ERA", 1.0, -273.15),
    "rain_mm": ("totalprecipitation_ERA", 1000.0, 0.0),
    "solar_wm2": ("surfacesolarradiationdownwards_ERA", 1.0 / 3600.0, 0.0),
    "dewpoint_c": ("dewpoint2meter_ERA", 1.0, -273.15),
    "surface_pressure_hpa": ("surfacepressure_ERA", 0.01, 0.0),
}
TEMPORAL = ["delta_w", "abs_delta_w", "hour_sin", "hour_cos", *CONVERSIONS]
THRESHOLDS = ["good_rain_max_mm_4h", "good_solar_min_sum_4h", "good_temp_min_c", "good_temp_max_c"]


# ============================================================
# Main: the whole procedure in one place
# ============================================================
def create_datasets(root=ROOT):
    """Build (or verify) both oracle-weather datasets in 04_Model_Inputs."""
    root = Path(root).resolve()
    inputs = root / "04_Model_Inputs"
    summary_folder = inputs / "oracle_weather"
    xgb_folder = inputs / "oracle_weather_indicators"
    weather_path = root / "02_Weather_data_ERA5/ERA5_interpolated_to_hive_locations.csv"
    weights_path = root / "01_Preliminaries/hourly_dataframe_new.csv"

    # Before computing anything: are the saved datasets present and unchanged?
    legacy_root, saved_summary, saved_xgb = saved_status(root, summary_folder, xgb_folder)
    source_hashes, threshold_hashes = input_hashes(root, inputs, weather_path, weights_path)

    baseline, temporal, static = read_feature_lists(inputs)
    tables, split_report = read_checked_splits(inputs, baseline)                      # step 1
    origins, requests, hourly = future_weather(tables, weather_path)                   # step 2
    summaries = future_summaries(hourly)                                               # step 3
    target_difference = check_target(requests, origins, weights_path)
    summary_csv, xgb_csv, threshold_values = build_output_tables(                     # step 4
        inputs, tables, hourly, summaries, split_report)
    summary_json, xgb_json = feature_contracts(                                        # step 5
        baseline, temporal, static, origins, hourly, target_difference, split_report, threshold_values)

    # Compare with the saved datasets, then write only what is missing.
    datasets = [
        (summary_folder, summary_csv, summary_json, saved_summary),
        (xgb_folder, xgb_csv, xgb_json, saved_xgb),
    ]
    check_existing_outputs(datasets, root, legacy_root, {**source_hashes, **threshold_hashes})
    save_missing_outputs(datasets, root, summary_folder, source_hashes, threshold_hashes)

    print(pd.DataFrame(split_report).to_string(index=False))
    print("TE/TFT: five future summaries. XGB: 25 historical + five future + three indicators.")
    print("No models trained. Existing datasets and estimation results were not overwritten.")


# ============================================================
# Step 1: read the existing splits and check that they are consistent
# ============================================================
def read_feature_lists(inputs):
    """Return the 25 HW tabular features and the sequential hourly/static channels."""
    baseline = pd.read_csv(inputs / "tabular_model_features.csv").feature.tolist()
    definitions = pd.read_csv(inputs / "sequential_model_features.csv")
    temporal = definitions.loc[definitions.model_group.ne("STATIC_HIVE"), "feature"].tolist()
    static = definitions.loc[definitions.model_group.eq("STATIC_HIVE"), "feature"].tolist()
    if len(baseline) != 25 or len(set(baseline)) != 25 or temporal != TEMPORAL or static != COORDS:
        raise ValueError("Expected 25 HW tabular features, nine hourly channels and two coordinates")
    return baseline, temporal, static


def check_tabular_split(table, window, split, baseline):
    """Check labels, missing values, forecast hours and absence of oracle columns."""
    if table.empty or not table.window_name.eq(window).all() or not table["sample"].eq(split).all():
        raise ValueError(f"Empty or incorrectly labelled split: {window}/{split}")
    finite(table, baseline + COORDS + [TARGET], f"{window}/{split}")
    # Origins at 09-15h; the target sums the changes of hours t+1,...,t+4.
    if not (table.ts_hour.dt.hour.between(9, 15) & table.target_n_future_hours.eq(4)
            & table.target_start_hour.eq(table.ts_hour.dt.hour + 1)
            & table.target_end_hour.eq(table.ts_hour.dt.hour + 4)).all():
        raise ValueError(f"Incorrect forecast hours or target horizon: {window}/{split}")
    if set(FUTURE + INDICATORS).intersection(table.columns):
        raise ValueError("Baseline data already contain oracle predictors")


def check_sequential_split(table, sequence):
    """Sequential models must use the same origins, targets and complete 25-hour histories."""
    if not sequence.is_sequence_origin.isin([0, 1]).all():
        raise ValueError("Invalid sequential origin flag")
    seq_origins = sequence.loc[sequence.is_sequence_origin.eq(1), KEYS + COORDS + [TARGET]]
    paired = table[KEYS + COORDS + [TARGET]].merge(
        seq_origins, on=KEYS, how="outer", suffixes=("_tab", "_seq"),
        indicator=True, validate="one_to_one")
    if not paired._merge.eq("both").all():
        raise ValueError("Tabular and sequential origins differ")
    for name in COORDS + [TARGET]:
        if not np.allclose(paired[name + "_tab"], paired[name + "_seq"], atol=1e-10, rtol=0):
            raise ValueError(f"Tabular and sequential values differ: {name}")
    # Every origin needs the hours t, t-1, ..., t-24 with no missing channel.
    history = table[KEYS].merge(pd.DataFrame({"lag": range(25)}), how="cross")
    history["history_time"] = history.ts_hour - pd.to_timedelta(history.lag, unit="h")
    history = history.merge(sequence[KEYS + TEMPORAL].rename(columns={"ts_hour": "history_time"}),
                            on=["hive_id", "history_time"], how="left", validate="many_to_one")
    finite(history, TEMPORAL, "25-hour histories")


def read_checked_splits(inputs, baseline):
    """Read every window/split, check it, and return the tables and a split report."""
    tables, split_report = {}, []
    for window in WINDOWS:
        for split in SPLITS:
            table = read_panel(inputs / window / f"tabular_{split}.csv")
            check_tabular_split(table, window, split, baseline)
            check_sequential_split(table, read_panel(inputs / window / f"sequential_{split}.csv"))
            groups = int(table.ts_hour.nunique())
            if split == "test" and groups != 98:
                raise ValueError(f"Expected 98 test date-hour groups in {window}")
            tables[window, split] = table
            split_report.append(dict(window=window, sample=split, rows=len(table),
                hives=int(table.hive_id.nunique()), date_hour_groups=groups,
                first_origin=str(table.ts_hour.min()), last_origin=str(table.ts_hour.max()),
                missing_future_hours=0, dropped_rows=0))
        # Train, validation and test must be separated by more than the 4-hour horizon.
        spans = [tables[window, split].ts_hour for split in SPLITS]
        if not (spans[0].max() + pd.Timedelta(hours=4) < spans[1].min()
                and spans[1].max() + pd.Timedelta(hours=4) < spans[2].min()):
            raise ValueError(f"Target horizons cross split boundaries in {window}")
    return tables, split_report


# ============================================================
# Step 2: match each origin to the weather at t+1, t+2, t+3 and t+4
# ============================================================
def future_weather(tables, weather_path):
    """Return the unique origins, the four future hours per origin, and their weather."""
    origins = pd.concat([t[KEYS + COORDS + [TARGET]] for t in tables.values()], ignore_index=True)
    origins = origins.drop_duplicates().sort_values(KEYS).reset_index(drop=True)
    if origins.duplicated(KEYS).any():
        raise ValueError("Overlapping windows disagree on target or location")
    requests = origins[KEYS + COORDS].merge(pd.DataFrame({"lead_hour": [1, 2, 3, 4]}), how="cross")
    requests["weather_time"] = requests.ts_hour + pd.to_timedelta(requests.lead_hour, unit="h")
    weather = read_panel(weather_path, KEYS + COORDS + [v[0] for v in CONVERSIONS.values()])
    weather = weather.rename(columns={"ts_hour": "weather_time", "latitude": "weather_latitude",
                                      "longitude": "weather_longitude"})
    hourly = requests.merge(weather, on=["hive_id", "weather_time"], how="left",
                            validate="many_to_one", indicator=True, sort=False)
    if not hourly._merge.eq("both").all():
        raise ValueError("Missing exact future weather hours; no imputation or dropped origins allowed")
    if not np.allclose(hourly[COORDS], hourly[["weather_latitude", "weather_longitude"]], atol=1e-10, rtol=0):
        raise ValueError("Future weather location differs from the origin; re-interpolate at the origin location")
    # Convert ERA5 units to the units of the historical weather predictors.
    for name, (source, multiplier, offset) in CONVERSIONS.items():
        hourly[name] = pd.to_numeric(hourly[source], errors="raise") * multiplier + offset
    finite(hourly, list(CONVERSIONS), "future weather")
    hourly = hourly[KEYS + COORDS + ["lead_hour", "weather_time"] + list(CONVERSIONS)]
    hourly = hourly.sort_values(KEYS + ["lead_hour"]).reset_index(drop=True)
    return origins, requests, hourly


# ============================================================
# Step 3: five future summaries, aligned with the four-hour target
# ============================================================
def future_summaries(hourly):
    """Mean temperature and dew point, summed rain and solar, pressure change P(t+4)-P(t+1)."""
    groups = hourly.groupby(KEYS, sort=True)
    summaries = groups.agg(
        oracle_temp_c_mean_next4h=("temp_c", "mean"),
        oracle_rain_mm_sum_next4h=("rain_mm", "sum"),
        oracle_solar_wm2_sum_next4h=("solar_wm2", "sum"),
        oracle_dewpoint_c_mean_next4h=("dewpoint_c", "mean"),
    )
    summaries[FUTURE[4]] = groups.surface_pressure_hpa.last() - groups.surface_pressure_hpa.first()
    return summaries.reset_index()[KEYS + FUTURE]


def check_target(requests, origins, weights_path):
    """Recompute the target from the hive weights at t+1,...,t+4; return the absolute differences.

    Future hive weights are used only to CHECK the target, never as predictors.
    """
    weights = read_panel(weights_path, KEYS + ["delta_w"]).rename(columns={"ts_hour": "weather_time"})
    target_hours = requests.merge(weights, on=["hive_id", "weather_time"], how="left", validate="many_to_one")
    finite(target_hours, ["delta_w"], "four target increments")
    recomputed = target_hours.groupby(KEYS).delta_w.sum()
    target_difference = (recomputed - origins.set_index(KEYS)[TARGET].reindex(recomputed.index)).abs()
    if target_difference.gt(1e-9).any():
        raise ValueError("Saved target differs from the sum of changes at t+1,...,t+4")
    return target_difference


# ============================================================
# Step 4: append the summaries; add three future indicators for XGB
# ============================================================
def saved_thresholds(inputs, window):
    """Read the weather-regime thresholds that were fitted on the training rows of a window."""
    saved_rules = pd.read_csv(inputs / window / "tabular_regime_thresholds.csv")
    if (saved_rules.threshold_name.duplicated().any() or not saved_rules.window_name.eq(window).all()
            or not saved_rules.fitted_sample.eq("train").all()):
        raise ValueError(f"Invalid saved weather thresholds: {window}")
    values = saved_rules.set_index("threshold_name").threshold_value
    rules = {name: float(values.loc[name]) for name in THRESHOLDS}
    if not np.isfinite(list(rules.values())).all() or rules["good_temp_min_c"] > rules["good_temp_max_c"]:
        raise ValueError(f"Non-finite or reversed thresholds: {window}")
    return rules


def add_indicators(extended, rules):
    """Apply the SAME inclusive HW rules to the future weather, without recalibrating thresholds."""
    xgb = extended.copy()
    xgb[INDICATORS[0]] = (xgb[FUTURE[1]] <= rules["good_rain_max_mm_4h"]).astype(float)
    xgb[INDICATORS[1]] = (xgb[FUTURE[2]] >= rules["good_solar_min_sum_4h"]).astype(float)
    xgb[INDICATORS[2]] = xgb[FUTURE[0]].between(
        rules["good_temp_min_c"], rules["good_temp_max_c"], inclusive="both").astype(float)
    return xgb


def build_output_tables(inputs, tables, hourly, summaries, split_report):
    """Return the CSV tables of both oracle datasets and the thresholds used per window."""
    summary_csv = {"future_weather_hourly.csv": hourly, "future_weather_aggregates.csv": summaries,
                   "validation_by_split.csv": pd.DataFrame(split_report)}
    xgb_csv, threshold_values, indicator_report, sequential_sources = {}, {}, [], []
    for window in WINDOWS:
        rules = saved_thresholds(inputs, window)
        threshold_values[window] = rules
        for split in SPLITS:
            original = tables[window, split]
            extended = original.merge(summaries, on=KEYS, how="left", validate="one_to_one", sort=False)
            finite(extended, FUTURE, "future summaries")
            # The historical columns must be unchanged by the merge.
            pd.testing.assert_frame_equal(extended[original.columns], original, check_exact=True)
            summary_csv[f"{window}/tabular_{split}.csv"] = extended
            summary_csv[f"{window}/future_inputs_{split}.csv"] = extended[
                ["window_id", "window_name", "sample"] + KEYS + COORDS + [TARGET] + FUTURE]
            sequential_sources.append(dict(window=window, sample=split,
                historical_sequence=str(inputs / window / f"sequential_{split}.csv"),
                future_inputs=f"{window}/future_inputs_{split}.csv"))
            xgb = add_indicators(extended, rules)
            xgb_csv[f"{window}/tabular_{split}.csv"] = xgb
            indicator_report.append(dict(window=window, split=split, n_rows=len(xgb),
                n_date_hours=xgb.ts_hour.nunique(), n_features=33,
                **{name: int(xgb[name].sum()) for name in INDICATORS}))
    summary_csv["sequential_sources.csv"] = pd.DataFrame(sequential_sources)
    summary_csv["future_feature_definitions.csv"] = pd.DataFrame([
        dict(feature=FUTURE[0], construction="mean T(t+1),...,T(t+4)", unit="degrees C"),
        dict(feature=FUTURE[1], construction="sum R(t+1),...,R(t+4)", unit="mm"),
        dict(feature=FUTURE[2], construction="sum S(t+1),...,S(t+4)", unit="sum of hourly mean W/m2 values; baseline convention"),
        dict(feature=FUTURE[3], construction="mean D(t+1),...,D(t+4)", unit="degrees C"),
        dict(feature=FUTURE[4], construction="P(t+4) - P(t+1)", unit="hPa"),
    ])
    xgb_csv["validation_by_split.csv"] = pd.DataFrame(indicator_report)
    return summary_csv, xgb_csv, threshold_values


# ============================================================
# Step 5: feature definitions expected by the model runners
# ============================================================
def feature_contracts(baseline, temporal, static, origins, hourly, target_difference,
                      split_report, threshold_values):
    """Return the JSON metadata of both datasets.

    Legacy field names and text are kept for compatibility with the old fits.
    """
    summary_contract = dict(
        comparison="H+W versus H+W plus realized future weather", target=TARGET,
        join_keys=KEYS, future_features=FUTURE,
        XGB=dict(baseline_features=baseline, oracle_features=baseline + FUTURE),
        TE=dict(historical_channels=temporal, sequence_length=25, static_features=static,
                planned_future_input="Five separate horizon summaries concatenated at the regression head"),
        TFT=dict(historical_channels=temporal, sequence_length=25, static_features=static, decoder_length=1,
                 planned_decoder_inputs=["hour_sin_at_t_plus_4", "hour_cos_at_t_plus_4"] + FUTURE),
        scaling="None here. Fit preprocessing on the training data during model estimation.",
        training_status="Dataset only; separate TE/TFT oracle adapters and training runners still required.",
    )
    validation = dict(unique_origins=len(origins), future_hour_rows=len(hourly), dropped_origins=0,
        missing_future_hours=0, changed_future_coordinates=0,
        max_target_reconstruction_error=float(target_difference.max()),
        historical_inputs_and_targets_preserved=True, test_groups_each_window=98, splits=split_report)
    xgb_contract = dict(experiment=XGB_EXPERIMENT, model="XGBoost", target=TARGET,
        baseline_features=baseline, future_features=FUTURE + INDICATORS,
        oracle_features=baseline + FUTURE + INDICATORS, thresholds=threshold_values,
        threshold_policy="Reuse saved baseline rules; no recalibration", future_hours=[1, 2, 3, 4],
        sequential_models="TE/TFT unchanged; use original completed oracle results")
    return ({"feature_contract.json": summary_contract, "validation_report.json": validation},
            {"feature_contract.json": xgb_contract})


# ============================================================
# Reading helpers
# ============================================================
def read_panel(path, usecols=None):
    """Read a hive-hour CSV and check that hive_id/ts_hour keys are unique, clean and hourly."""
    frame = pd.read_csv(path, usecols=usecols, dtype={"hive_id": "string"},
                        float_precision="round_trip", low_memory=False)
    frame["ts_hour"] = pd.to_datetime(frame.ts_hour, errors="raise")
    if (frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any()
            or frame.hive_id.str.strip().eq("").any()
            or not frame.hive_id.eq(frame.hive_id.str.strip()).all()):
        raise ValueError(f"Missing, duplicate or malformed hive-hour keys: {path}")
    if frame.ts_hour.dt.tz is not None or not frame.ts_hour.eq(frame.ts_hour.dt.floor("h")).all():
        raise ValueError(f"Expected timezone-naive, exact hourly timestamps: {path}")
    return frame


def finite(frame, columns, name):
    """Stop if any of the columns has a missing or infinite value."""
    if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"Missing or non-finite values in {name}")


# ============================================================
# Bookkeeping: protecting the saved datasets
# ------------------------------------------------------------
# Each saved dataset has a manifest.json with SHA-256 hashes of its inputs and
# outputs. The saved manifests were written in an earlier copy of the project,
# so their Windows paths are translated to this folder first.
# ============================================================
def file_hash(path):
    """SHA-256 of a file, read in 1 MB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recorded_path(filename, root, legacy_root, base=None):
    """Resolve saved paths even after renaming or relocating the project."""
    windows = PureWindowsPath(str(filename))
    local = Path(filename)
    if ".." in windows.parts:
        raise ValueError(f"Parent traversal in saved path: {filename}")
    if local.is_absolute() and local.resolve().is_relative_to(root):
        result = local.resolve()
    elif windows.is_absolute() and legacy_root:
        relative = windows.relative_to(PureWindowsPath(legacy_root))
        result = (root / Path(*relative.parts)).resolve()
    elif local.is_absolute() or windows.drive or windows.root:
        raise ValueError(f"Unknown absolute saved path: {filename}")
    else:
        result = ((base or root) / Path(*windows.parts)).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Saved path leaves the project: {filename}")
    return result


def verify_saved(folder, experiment, root, legacy_root, output_base):
    """Check all saved data hashes; never replace partial or changed outputs."""
    if not folder.exists() or not any(folder.iterdir()):
        return False
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["experiment"] != experiment:
        raise ValueError(f"Different experiment in {folder}")
    for key, base in (("source_sha256", root), ("output_sha256", output_base)):
        for name, expected in manifest[key].items():
            path = recorded_path(name, root, legacy_root, base)
            if file_hash(path) != expected:
                raise ValueError(f"Saved source or output changed: {path}")
    return True


def saved_status(root, summary_folder, xgb_folder):
    """Return the old project root of the saved manifests and whether each dataset is saved."""
    legacy_root = None
    if (summary_folder / "manifest.json").exists():
        legacy_root = json.loads((summary_folder / "manifest.json").read_text(encoding="utf-8"))["source_root"]
    saved_summary = verify_saved(summary_folder, EXPERIMENT, root, legacy_root, summary_folder)
    saved_xgb = verify_saved(xgb_folder, XGB_EXPERIMENT, root, legacy_root, root)
    return legacy_root, saved_summary, saved_xgb


def input_hashes(root, inputs, weather_path, weights_path):
    """Hashes of every input file, and of the saved weather thresholds of each window."""
    sources = [weather_path, weights_path, inputs / "tabular_model_features.csv",
               inputs / "sequential_model_features.csv"]
    sources += [inputs / w / f"{kind}_{s}.csv"
                for w in WINDOWS for s in SPLITS for kind in ("tabular", "sequential")]
    source_hashes = {p.relative_to(root).as_posix(): file_hash(p) for p in sources}
    threshold_hashes = {f"04_Model_Inputs/{w}/tabular_regime_thresholds.csv":
                        file_hash(inputs / w / "tabular_regime_thresholds.csv") for w in WINDOWS}
    return source_hashes, threshold_hashes


def check_existing_outputs(datasets, root, legacy_root, source_hashes):
    """Saved datasets must equal the recomputed ones exactly; sources must not have changed."""
    for folder, csv_files, json_files, exists in datasets:
        if not exists:
            continue
        for name, expected in csv_files.items():
            dates = [c for c in expected if pd.api.types.is_datetime64_any_dtype(expected[c])]
            actual = pd.read_csv(folder / name, dtype={"hive_id": "string"},
                                 parse_dates=dates, float_precision="round_trip")
            if name == "sequential_sources.csv":
                actual["historical_sequence"] = actual.historical_sequence.map(
                    lambda p: str(recorded_path(p, root, legacy_root)))
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        for name, expected in json_files.items():
            if json.loads((folder / name).read_text(encoding="utf-8")) != expected:
                raise ValueError(f"Recomputed metadata differ from saved data: {folder / name}")
    for name, expected in source_hashes.items():
        if file_hash(root / name) != expected:
            raise ValueError(f"Source changed during construction: {name}")


def summary_manifest(root, source_hashes, output_hashes):
    """Manifest of the five-summary dataset used by TE and TFT."""
    return dict(experiment=EXPERIMENT, created_utc=datetime.now(timezone.utc).isoformat(),
        source_root=str(root), source_sha256=source_hashes,
        builder_sha256=file_hash(__file__), output_sha256=output_hashes,
        assumptions=[
            "Existing timestamp/timezone alignment is preserved, not independently re-established.",
            "ERA5 units and hourly accumulation conventions match the baseline weather builder.",
            "Future weather is unavailable at forecast time: retrospective oracle experiment only.",
            "Coordinates equal the origin coordinates at all four future hours; otherwise construction stops.",
        ])


def xgb_manifest(root, folder, summary_folder, source_hashes, threshold_hashes, output_hashes):
    """Manifest of the XGB dataset; its sources include the saved summary dataset."""
    parent_manifest = json.loads((summary_folder / "manifest.json").read_text(encoding="utf-8"))
    summary_sources = {(summary_folder / name).relative_to(root).as_posix(): digest
                       for name, digest in parent_manifest["output_sha256"].items()}
    summary_sources[(summary_folder / "manifest.json").relative_to(root).as_posix()] = file_hash(summary_folder / "manifest.json")
    return dict(experiment=XGB_EXPERIMENT, python_version=platform.python_version(),
        source_sha256={**source_hashes, **summary_sources, **threshold_hashes},
        output_sha256={(folder / name).relative_to(root).as_posix(): digest for name, digest in output_hashes.items()},
        code_sha256={Path(__file__).resolve().relative_to(root).as_posix(): file_hash(__file__)})


def save_missing_outputs(datasets, root, summary_folder, source_hashes, threshold_hashes):
    """Write the datasets that do not exist yet, each with a manifest of hashes."""
    for folder, csv_files, json_files, exists in datasets:
        if exists:
            print(f"Verified identical values; existing files kept: {folder}", flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        for name, frame in csv_files.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S" if folder == summary_folder else None)
        for name, document in json_files.items():
            (folder / name).write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        output_hashes = {name: file_hash(folder / name) for name in [*csv_files, *json_files]}
        if folder == summary_folder:
            manifest = summary_manifest(root, source_hashes, output_hashes)
        else:
            manifest = xgb_manifest(root, folder, summary_folder, source_hashes, threshold_hashes, output_hashes)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Created: {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Codes project folder")
    create_datasets(parser.parse_args().root)
