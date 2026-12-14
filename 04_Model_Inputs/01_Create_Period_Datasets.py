# -*- coding: utf-8 -*-
"""Create the prepared train, validation, and test CSV files used by models.

Stage 03 creates one complete tabular dataset and one complete sequential
dataset.  This intermediate stage performs the operations that define an
estimation sample:

1. split both datasets into the early, mid, and late biological windows;
2. estimate tabular regime thresholds from each training sample only;
3. apply those thresholds unchanged to validation and test rows;
4. save model-ready period CSV files, threshold tables, and an audit manifest.

No feature scaling or model-specific missing-value filtering occurs here.
The script runs at module scope so its variables remain visible in Spyder.
"""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# -----------------------------
# Paths and shared contract
# -----------------------------

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "06_Models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

import model_config as cfg


TABULAR_SOURCE_CSV = ROOT / "03_Merging" / "tabular_model_dataset.csv"
SEQUENTIAL_SOURCE_CSV = ROOT / "03_Merging" / "sequential_model_dataset.csv"
TABULAR_SOURCE_FEATURES_CSV = ROOT / "03_Merging" / "tabular_model_features.csv"
SEQUENTIAL_SOURCE_FEATURES_CSV = (
    ROOT / "03_Merging" / "sequential_model_features.csv"
)

OUTPUT_DIR = ROOT / "04_Model_Inputs"
TABULAR_FEATURES_CSV = OUTPUT_DIR / "tabular_model_features.csv"
SEQUENTIAL_FEATURES_CSV = OUTPUT_DIR / "sequential_model_features.csv"
MANIFEST_CSV = OUTPUT_DIR / "period_manifest.csv"
SEQUENCE_ORIGIN_COL = "is_sequence_origin"
SEQUENCE_CONTEXT_HOURS = 24

# -----------------------------
# Regime definitions
# -----------------------------

LOW_REGIME_QUANTILE = 0.25
HIGH_REGIME_QUANTILE = 0.75

GOOD_RAIN_MAX_MM_4H = 0.1
GOOD_SOLAR_MIN_SUM_4H = 2200.0
GOOD_TEMP_MIN_C = 18.0
GOOD_TEMP_MAX_C = 30.0

EXPECTED_HIVE_REGIMES = [
    "rolling_high_recent_activity_regime",
    "rolling_low_recent_activity_regime",
    "recent_net_gain_regime",
    "recent_net_loss_regime",
]
EXPECTED_WEATHER_REGIMES = [
    "weather_dry_regime",
    "weather_solar_good_range_regime",
    "weather_temp_good_range_regime",
]
REGIME_SOURCE_COLUMNS = [
    "recent_abs_delta_sum_4h",
    "recent_delta_sum_4h",
    "rain_mm_sum_4h",
    "solar_wm2_sum_4h",
    "temp_c_mean_4h",
]


def load_tabular_data(path):
    """Load and validate the complete tabular dataset produced by stage 03."""
    data = pd.read_csv(path, low_memory=False)
    required = {
        cfg.HIVE_COL,
        cfg.TIME_COL,
        "date",
        "hour",
        cfg.LAT_COL,
        cfg.LON_COL,
        cfg.TARGET_COL,
        "target_n_future_hours",
        "target_end_hour",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise RuntimeError(f"Tabular dataset is missing columns: {missing}")

    data[cfg.HIVE_COL] = data[cfg.HIVE_COL].astype("string").str.strip()
    data[cfg.TIME_COL] = pd.to_datetime(data[cfg.TIME_COL], errors="coerce")
    data["hour"] = pd.to_numeric(data["hour"], errors="coerce")
    data[cfg.TARGET_COL] = pd.to_numeric(data[cfg.TARGET_COL], errors="coerce")
    data["split_date"] = data[cfg.TIME_COL].dt.normalize()
    data = data[
        data["hour"].isin(cfg.FORECAST_HOURS) & data[cfg.TARGET_COL].notna()
    ].copy()

    if data.duplicated([cfg.HIVE_COL, cfg.TIME_COL]).any():
        raise RuntimeError("Tabular dataset contains duplicate hive-hour keys.")
    if sorted(data["hour"].astype(int).unique().tolist()) != cfg.FORECAST_HOURS:
        raise RuntimeError("Tabular dataset does not contain all forecast-origin hours.")
    if not data["target_n_future_hours"].eq(cfg.HORIZON_HOURS).all():
        raise RuntimeError("Some tabular rows do not have a complete four-hour target.")
    if int(data["target_end_hour"].max()) != cfg.LAST_TARGET_HOUR:
        raise RuntimeError("Latest tabular target hour is not 19:00.")
    return data


def split_window(data, window):
    """Split a dataset into chronological train, validation, and test rows."""
    train_start, valid_start, test_start, test_end = window
    train = data[
        data["split_date"].ge(train_start) & data["split_date"].lt(valid_start)
    ].copy()
    validation = data[
        data["split_date"].ge(valid_start) & data["split_date"].lt(test_start)
    ].copy()
    test = data[
        data["split_date"].ge(test_start) & data["split_date"].le(test_end)
    ].copy()
    return train, validation, test


def read_feature_contract(path):
    """Read a feature-contract CSV and reject malformed or obsolete rows."""
    contract = pd.read_csv(path)
    required = {"model_group", "feature"}
    if not required.issubset(contract.columns):
        raise RuntimeError(f"Malformed feature contract: {path}")

    contract = contract.dropna(subset=["model_group", "feature"]).copy()
    contract["model_group"] = contract["model_group"].astype(str)
    contract["feature"] = contract["feature"].astype(str)
    contract = contract.drop_duplicates().reset_index(drop=True)

    obsolete = [
        feature
        for feature in contract["feature"]
        if "vpd" in feature.lower() or "wind" in feature.lower()
    ]
    if obsolete:
        raise RuntimeError(f"Obsolete VPD/wind features remain in {path}: {obsolete}")
    return contract


def features_in_group(contract, group):
    """Return the features of one model group, in order and without duplicates."""
    features = contract.loc[contract["model_group"].eq(group), "feature"].tolist()
    if not features:
        raise RuntimeError(f"Feature contract does not define {group}.")
    return list(dict.fromkeys(features))


def file_sha256(path):
    """Return a reproducible hash without loading an entire file into memory."""
    digest = sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def calibrate_regimes(train):
    """Estimate quantile thresholds from one tabular training sample only."""
    recent_abs = pd.to_numeric(
        train["recent_abs_delta_sum_4h"], errors="coerce"
    ).dropna()
    recent_net = pd.to_numeric(
        train["recent_delta_sum_4h"], errors="coerce"
    ).dropna()
    if recent_abs.empty or recent_net.empty:
        raise RuntimeError("Cannot calibrate regimes because training values are missing.")

    return {
        "rolling_low_recent_activity": float(
            recent_abs.quantile(LOW_REGIME_QUANTILE)
        ),
        "rolling_high_recent_activity": float(
            recent_abs.quantile(HIGH_REGIME_QUANTILE)
        ),
        "recent_net_loss_threshold": float(
            recent_net.quantile(LOW_REGIME_QUANTILE)
        ),
        "recent_net_gain_threshold": float(
            recent_net.quantile(HIGH_REGIME_QUANTILE)
        ),
        "good_rain_max_mm_4h": GOOD_RAIN_MAX_MM_4H,
        "good_solar_min_sum_4h": GOOD_SOLAR_MIN_SUM_4H,
        "good_temp_min_c": GOOD_TEMP_MIN_C,
        "good_temp_max_c": GOOD_TEMP_MAX_C,
    }


def apply_regimes(frame, thresholds):
    """Add four hive and three weather indicators using fixed thresholds."""
    out = frame.copy()

    recent_abs = pd.to_numeric(out["recent_abs_delta_sum_4h"], errors="coerce")
    recent_net = pd.to_numeric(out["recent_delta_sum_4h"], errors="coerce")
    out["rolling_high_recent_activity_regime"] = (
        recent_abs >= thresholds["rolling_high_recent_activity"]
    ).astype(float).where(recent_abs.notna())
    out["rolling_low_recent_activity_regime"] = (
        recent_abs <= thresholds["rolling_low_recent_activity"]
    ).astype(float).where(recent_abs.notna())
    out["recent_net_gain_regime"] = (
        recent_net >= thresholds["recent_net_gain_threshold"]
    ).astype(float).where(recent_net.notna())
    out["recent_net_loss_regime"] = (
        recent_net <= thresholds["recent_net_loss_threshold"]
    ).astype(float).where(recent_net.notna())

    rain = pd.to_numeric(out["rain_mm_sum_4h"], errors="coerce")
    solar = pd.to_numeric(out["solar_wm2_sum_4h"], errors="coerce")
    temp = pd.to_numeric(out["temp_c_mean_4h"], errors="coerce")

    out["weather_dry_regime"] = (
        rain <= thresholds["good_rain_max_mm_4h"]
    ).astype(float).where(rain.notna())
    out["weather_solar_good_range_regime"] = (
        solar >= thresholds["good_solar_min_sum_4h"]
    ).astype(float).where(solar.notna())
    out["weather_temp_good_range_regime"] = temp.between(
        thresholds["good_temp_min_c"],
        thresholds["good_temp_max_c"],
        inclusive="both",
    ).astype(float).where(temp.notna())
    return out


def validate_matching_observations(tabular, sequential, description):
    """Require identical labeled forecast origins in the two branches."""
    if SEQUENCE_ORIGIN_COL in sequential.columns:
        sequential = sequential[
            sequential[SEQUENCE_ORIGIN_COL].eq(1)
            & sequential[cfg.TARGET_COL].notna()
        ].copy()
    else:
        sequential = sequential[sequential[cfg.TARGET_COL].notna()].copy()
    columns = [cfg.HIVE_COL, cfg.TIME_COL, cfg.TARGET_COL]
    left = tabular[columns].sort_values([cfg.HIVE_COL, cfg.TIME_COL]).reset_index(drop=True)
    right = sequential[columns].sort_values([cfg.HIVE_COL, cfg.TIME_COL]).reset_index(drop=True)

    if len(left) != len(right):
        raise RuntimeError(f"{description}: tabular/sequential row counts differ.")
    if not left[[cfg.HIVE_COL, cfg.TIME_COL]].equals(
        right[[cfg.HIVE_COL, cfg.TIME_COL]]
    ):
        raise RuntimeError(f"{description}: tabular/sequential keys differ.")
    if not np.allclose(
        left[cfg.TARGET_COL].to_numpy(dtype=float),
        right[cfg.TARGET_COL].to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise RuntimeError(f"{description}: tabular/sequential targets differ.")


def load_sequential_long_data(path):
    """Load the simple full-hour sequential panel without discarding context."""
    data = pd.read_csv(path, low_memory=False)
    required = {
        cfg.HIVE_COL,
        cfg.TIME_COL,
        "date",
        "hour",
        cfg.LAT_COL,
        cfg.LON_COL,
        cfg.TARGET_COL,
        "target_n_future_hours",
        "target_end_hour",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise RuntimeError(f"Sequential long dataset is missing: {missing}")
    if any("_seq_lag" in column for column in data.columns):
        raise RuntimeError("Sequential long dataset still contains lag columns.")

    data[cfg.HIVE_COL] = data[cfg.HIVE_COL].astype("string").str.strip()
    data[cfg.TIME_COL] = pd.to_datetime(data[cfg.TIME_COL], errors="coerce")
    data["hour"] = pd.to_numeric(data["hour"], errors="coerce")
    data[cfg.TARGET_COL] = pd.to_numeric(data[cfg.TARGET_COL], errors="coerce")
    data = data.dropna(subset=[cfg.HIVE_COL, cfg.TIME_COL])
    data["split_date"] = data[cfg.TIME_COL].dt.normalize()
    data = data.sort_values([cfg.HIVE_COL, cfg.TIME_COL]).reset_index(drop=True)
    if data.duplicated([cfg.HIVE_COL, cfg.TIME_COL]).any():
        raise RuntimeError("Sequential long dataset has duplicate hive-hour rows.")
    if sorted(data["hour"].dropna().astype(int).unique().tolist()) != list(range(24)):
        raise RuntimeError("Sequential long dataset must retain all 24 hours.")
    return data


def build_sequence_period(data, start, end, inclusive_end):
    """Keep labeled origins in one split plus their preceding 24-hour context."""
    origin_date = data[cfg.TIME_COL].dt.normalize()
    origin_mask = data[cfg.TARGET_COL].notna() & data["hour"].isin(cfg.FORECAST_HOURS)
    if inclusive_end:
        origin_mask &= origin_date.ge(start) & origin_date.le(end)
    else:
        origin_mask &= origin_date.ge(start) & origin_date.lt(end)

    origins = data.loc[origin_mask, [cfg.HIVE_COL, cfg.TIME_COL]]
    if origins.empty:
        raise RuntimeError("A sequential period contains no forecast origins.")

    first_context_hour = origins[cfg.TIME_COL].min() - pd.Timedelta(
        hours=SEQUENCE_CONTEXT_HOURS
    )
    last_origin_hour = origins[cfg.TIME_COL].max()
    period = data[
        data[cfg.TIME_COL].between(first_context_hour, last_origin_hour, inclusive="both")
    ].copy()

    origin_keys = pd.MultiIndex.from_frame(origins)
    period_keys = pd.MultiIndex.from_frame(period[[cfg.HIVE_COL, cfg.TIME_COL]])
    period[SEQUENCE_ORIGIN_COL] = period_keys.isin(origin_keys).astype(int)

    # Context rows carry series values only. Removing their labels prevents any
    # accidental use of targets outside the selected split.
    target_metadata = [
        cfg.TARGET_COL,
        "target_n_future_hours",
        "target_start_hour",
        "target_end_hour",
    ]
    period.loc[period[SEQUENCE_ORIGIN_COL].eq(0), target_metadata] = np.nan
    return period.sort_values([cfg.HIVE_COL, cfg.TIME_COL]).reset_index(drop=True)


def sequence_origins(frame):
    """Return only labeled origin rows from a prepared long sequence panel."""
    return frame[
        frame[SEQUENCE_ORIGIN_COL].eq(1) & frame[cfg.TARGET_COL].notna()
    ].copy()


def validate_split(frame, window, sample_name, description):
    """Check uniqueness and the exact date boundaries for one period."""
    if frame.empty:
        raise RuntimeError(f"{description} is empty.")
    if frame.duplicated([cfg.HIVE_COL, cfg.TIME_COL]).any():
        raise RuntimeError(f"{description} contains duplicate hive-hour keys.")

    train_start, valid_start, test_start, test_end = window
    if sample_name == "train":
        inside = frame["split_date"].ge(train_start) & frame["split_date"].lt(
            valid_start
        )
    elif sample_name == "validation":
        inside = frame["split_date"].ge(valid_start) & frame["split_date"].lt(
            test_start
        )
    elif sample_name == "test":
        inside = frame["split_date"].ge(test_start) & frame["split_date"].le(
            test_end
        )
    else:
        raise RuntimeError(f"Unknown sample: {sample_name}")

    if not inside.all():
        raise RuntimeError(f"{description} contains rows outside its period.")


def validate_disjoint_samples(samples, description):
    """Require train, validation, and test keys to be disjoint within a window."""
    key_sets = {
        name: set(zip(frame[cfg.HIVE_COL], frame[cfg.TIME_COL]))
        for name, frame in samples.items()
    }
    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    for left, right in pairs:
        if key_sets[left] & key_sets[right]:
            raise RuntimeError(f"{description}: {left} and {right} overlap.")


def add_period_metadata(frame, window_id, window_name, sample_name):
    """Add explicit audit labels and remove the internal split helper column."""
    out = frame.drop(columns=["split_date"], errors="ignore").copy()
    out.insert(0, "sample", sample_name)
    out.insert(0, "window_name", window_name)
    out.insert(0, "window_id", window_id)
    return out


def manifest_row(
    output_path,
    file_type,
    model_family,
    source_path,
    source_hash,
    frame,
    window_id="",
    window_name="",
    sample="",
):
    """Describe one generated CSV in the audit manifest."""
    if cfg.TIME_COL in frame.columns and not frame.empty:
        timestamps = pd.to_datetime(frame[cfg.TIME_COL], errors="coerce")
        minimum_timestamp = timestamps.min()
        maximum_timestamp = timestamps.max()
        hive_count = frame[cfg.HIVE_COL].nunique()
    else:
        minimum_timestamp = ""
        maximum_timestamp = ""
        hive_count = ""

    return {
        "file_type": file_type,
        "model_family": model_family,
        "window_id": window_id,
        "window_name": window_name,
        "sample": sample,
        "file_path": str(output_path.relative_to(ROOT)),
        "row_count": len(frame),
        "hive_count": hive_count,
        "minimum_timestamp": minimum_timestamp,
        "maximum_timestamp": maximum_timestamp,
        "source_dataset": str(source_path.relative_to(ROOT)),
        "source_sha256": source_hash,
        "output_sha256": file_sha256(output_path),
    }


# -----------------------------
# Create prepared model inputs
# -----------------------------

tabular_contract = read_feature_contract(TABULAR_SOURCE_FEATURES_CSV)
sequential_contract = read_feature_contract(SEQUENTIAL_SOURCE_FEATURES_CSV)
hive_regimes = features_in_group(tabular_contract, "TABULAR_HIVE_REGIMES")
weather_regimes = features_in_group(tabular_contract, "TABULAR_WEATHER_REGIMES")

if hive_regimes != EXPECTED_HIVE_REGIMES:
    raise RuntimeError(f"Hive regimes are {hive_regimes}; expected {EXPECTED_HIVE_REGIMES}.")
if weather_regimes != EXPECTED_WEATHER_REGIMES:
    raise RuntimeError(
        f"Weather regimes are {weather_regimes}; expected {EXPECTED_WEATHER_REGIMES}."
    )


def check_stage03_columns(tabular_data, sequential_data):
    """Stage 03 must provide the regime sources but no regimes and no VPD columns."""
    missing_sources = [
        column for column in REGIME_SOURCE_COLUMNS if column not in tabular_data.columns
    ]
    if missing_sources:
        raise RuntimeError(f"Tabular regime sources are missing: {missing_sources}")
    unexpected_regimes = [
        column
        for column in hive_regimes + weather_regimes
        if column in tabular_data.columns
    ]
    if unexpected_regimes:
        raise RuntimeError(
            "Stage-03 tabular data already contains period-specific regimes: "
            f"{unexpected_regimes}"
        )
    if any("vpd" in column.lower() for column in tabular_data.columns):
        raise RuntimeError("The stage-03 tabular dataset still contains a VPD column.")
    if any("vpd" in column.lower() for column in sequential_data.columns):
        raise RuntimeError("The stage-03 sequential dataset still contains a VPD column.")


def save_feature_contracts(output_dir):
    """Copy both feature contracts to the output folder; return their manifest rows."""
    tabular_contract_hash = file_sha256(TABULAR_SOURCE_FEATURES_CSV)
    sequential_contract_hash = file_sha256(SEQUENTIAL_SOURCE_FEATURES_CSV)

    tabular_features_path = output_dir / "tabular_model_features.csv"
    sequential_features_path = output_dir / "sequential_model_features.csv"
    tabular_contract.to_csv(tabular_features_path, index=False)
    sequential_contract.to_csv(sequential_features_path, index=False)

    return [
        manifest_row(
            tabular_features_path,
            "feature_contract",
            "tabular",
            TABULAR_SOURCE_FEATURES_CSV,
            tabular_contract_hash,
            tabular_contract,
        ),
        manifest_row(
            sequential_features_path,
            "feature_contract",
            "sequential",
            SEQUENTIAL_SOURCE_FEATURES_CSV,
            sequential_contract_hash,
            sequential_contract,
        ),
    ]


def sequential_window_samples(sequential_data, window):
    """Cut the sequential panel into train, validation and test periods with context."""
    train_start, valid_start, test_start, test_end = window
    return {
        "train": build_sequence_period(
            sequential_data, train_start, valid_start, inclusive_end=False
        ),
        "validation": build_sequence_period(
            sequential_data, valid_start, test_start, inclusive_end=False
        ),
        "test": build_sequence_period(
            sequential_data, test_start, test_end, inclusive_end=True
        ),
    }


def check_sample_pair(tabular_frame, sequential_frame, window, window_name, sample_name):
    """Check dates, matching origins and binary regimes of one tabular/sequential sample."""
    validate_split(
        tabular_frame,
        window,
        sample_name,
        f"Tabular {window_name} {sample_name}",
    )
    validate_split(
        sequence_origins(sequential_frame),
        window,
        sample_name,
        f"Sequential {window_name} {sample_name}",
    )
    validate_matching_observations(
        tabular_frame,
        sequential_frame,
        f"{window_name} {sample_name}",
    )
    for regime in hive_regimes + weather_regimes:
        observed = set(tabular_frame[regime].dropna().unique())
        if not observed.issubset({0.0, 1.0}):
            raise RuntimeError(
                f"{window_name} {sample_name}: "
                f"{regime} is not binary."
            )


def save_sample_pair(tabular_frame, sequential_frame, window_dir, window_id, window_name,
                     sample_name, sources):
    """Write one tabular and one sequential sample; return their paths and manifest rows."""
    tabular_source, tabular_source_hash, sequential_source, sequential_source_hash = sources
    tabular_output = add_period_metadata(
        tabular_frame, window_id, window_name, sample_name
    )
    sequential_output = add_period_metadata(
        sequential_frame, window_id, window_name, sample_name
    )
    tabular_path = window_dir / f"tabular_{sample_name}.csv"
    sequential_path = window_dir / f"sequential_{sample_name}.csv"
    tabular_output.to_csv(tabular_path, index=False)
    sequential_output.to_csv(sequential_path, index=False)

    rows = [
        manifest_row(
            tabular_path,
            "period_dataset",
            "tabular",
            tabular_source,
            tabular_source_hash,
            tabular_output,
            window_id,
            window_name,
            sample_name,
        ),
        manifest_row(
            sequential_path,
            "period_dataset",
            "sequential",
            sequential_source,
            sequential_source_hash,
            sequential_output,
            window_id,
            window_name,
            sample_name,
        ),
    ]
    return tabular_path, sequential_path, rows


def threshold_table(thresholds, window_id, window_name, window, training_rows):
    """One row per regime threshold, with the training period it was fitted on."""
    train_start, valid_start, _, _ = window
    return pd.DataFrame(
        [
            {
                "window_id": window_id,
                "window_name": window_name,
                "threshold_name": name,
                "threshold_value": value,
                "fitted_sample": "train",
                "training_start": train_start.date(),
                "training_end": (valid_start - pd.Timedelta(days=1)).date(),
                "training_rows": training_rows,
            }
            for name, value in thresholds.items()
        ]
    )


def window_summary(window_id, window_name, window, hives, raw_tabular_samples):
    """Row counts and date ranges of one biological window."""
    train_start, valid_start, test_start, test_end = window
    return {
        "window_id": window_id,
        "window_name": window_name,
        "hives": hives,
        "train_rows": len(raw_tabular_samples["train"]),
        "validation_rows": len(raw_tabular_samples["validation"]),
        "test_rows": len(raw_tabular_samples["test"]),
        "train_start": train_start.date(),
        "train_end": (valid_start - pd.Timedelta(days=1)).date(),
        "validation_start": valid_start.date(),
        "validation_end": (test_start - pd.Timedelta(days=1)).date(),
        "test_start": test_start.date(),
        "test_end": test_end.date(),
    }


def prepare_window(tabular_data, sequential_data, window_id, window_name, window,
                   output_dir, sources):
    """Split, label, check and save one window; return manifest rows, summary and paths."""
    tabular_train, tabular_validation, tabular_test = split_window(
        tabular_data, window
    )
    raw_tabular_samples = {
        "train": tabular_train,
        "validation": tabular_validation,
        "test": tabular_test,
    }
    sequential_samples = sequential_window_samples(sequential_data, window)

    # Regime thresholds come from the training rows only and are reused unchanged.
    thresholds = calibrate_regimes(tabular_train)
    tabular_samples = {
        name: apply_regimes(frame, thresholds)
        for name, frame in raw_tabular_samples.items()
    }
    validate_disjoint_samples(tabular_samples, f"Tabular {window_name}")
    validate_disjoint_samples(
        {name: sequence_origins(frame) for name, frame in sequential_samples.items()},
        f"Sequential origins {window_name}",
    )

    window_dir = output_dir / window_name
    window_dir.mkdir(parents=True, exist_ok=True)
    paths = {"tabular": {}, "sequential": {}}
    manifest_rows = []

    for sample_name in ["train", "validation", "test"]:
        tabular_frame = tabular_samples[sample_name]
        sequential_frame = sequential_samples[sample_name]
        check_sample_pair(tabular_frame, sequential_frame, window, window_name, sample_name)
        tabular_path, sequential_path, rows = save_sample_pair(
            tabular_frame, sequential_frame, window_dir, window_id, window_name,
            sample_name, sources,
        )
        paths["tabular"][sample_name] = tabular_path
        paths["sequential"][sample_name] = sequential_path
        manifest_rows.extend(rows)

    thresholds_frame = threshold_table(
        thresholds, window_id, window_name, window, len(tabular_train)
    )
    threshold_path = window_dir / "tabular_regime_thresholds.csv"
    thresholds_frame.to_csv(threshold_path, index=False)
    tabular_source, tabular_source_hash = sources[0], sources[1]
    manifest_rows.append(
        manifest_row(
            threshold_path,
            "regime_thresholds",
            "tabular",
            tabular_source,
            tabular_source_hash,
            thresholds_frame,
            window_id,
            window_name,
            "train",
        )
    )
    summary = window_summary(
        window_id, window_name, window, tabular_data[cfg.HIVE_COL].nunique(),
        raw_tabular_samples,
    )
    return manifest_rows, summary, paths


def prepare_inputs(tabular_source, sequential_source, output_dir):
    """Prepare the complete set of biological-window model inputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tabular_data = load_tabular_data(tabular_source)
    sequential_data = load_sequential_long_data(sequential_source)
    validate_matching_observations(
        tabular_data, sequential_data, "Complete datasets"
    )
    check_stage03_columns(tabular_data, sequential_data)
    sources = (
        tabular_source,
        file_sha256(tabular_source),
        sequential_source,
        file_sha256(sequential_source),
    )

    manifest_rows = save_feature_contracts(output_dir)
    period_summaries = []
    prepared_periods = {}

    window_records, _ = cfg.select_windows("all")
    for window_id, window_name, window in window_records:
        rows, summary, paths = prepare_window(
            tabular_data, sequential_data, window_id, window_name, window,
            output_dir, sources,
        )
        manifest_rows.extend(rows)
        period_summaries.append(summary)
        prepared_periods[window_name] = paths

    period_manifest = pd.DataFrame(manifest_rows)
    period_manifest.to_csv(output_dir / "period_manifest.csv", index=False)
    period_summary = pd.DataFrame(period_summaries)
    period_summary.to_csv(output_dir / "period_summary.csv", index=False)
    print("=" * 90)
    print("Prepared model-input periods")
    print(period_summary.to_string(index=False))
    print(f"Saved feature contracts and manifest in: {output_dir}\n")
    return {
        "period_summary": period_summary,
        "period_manifest": period_manifest,
        "prepared_periods": prepared_periods,
    }


prepared_inputs = prepare_inputs(
    TABULAR_SOURCE_CSV, SEQUENTIAL_SOURCE_CSV, OUTPUT_DIR
)
period_summary = prepared_inputs["period_summary"]
period_manifest = prepared_inputs["period_manifest"]
prepared_periods = prepared_inputs["prepared_periods"]

