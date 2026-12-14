# -*- coding: utf-8 -*-
"""Create the final tabular dataset and the long sequential dataset.

The tabular dataset contains one row per valid forecast origin and the
engineered regressors created in stages 01 and 02.

The sequential dataset is deliberately different: it is a simple long hourly
panel with one row per hive and hour.  It stores raw time-series channels only.
LSTM and Transformer code later converts this panel into 25-step tensors
covering t-24, ..., t.  No tensor-shaped ``*_seq_lagXX`` columns are saved here.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# -----------------------------
# Paths and experiment contract
# -----------------------------

ROOT = Path(__file__).resolve().parents[1]

HIVE_FEATURES_CSV = ROOT / "01_Preliminaries" / "hourly_features_target_model.csv"
HIVE_COLUMNS_CSV = ROOT / "01_Preliminaries" / "hourly_features_target_columns.csv"
WEATHER_FEATURES_CSV = (
    ROOT
    / "02_Weather_data_ERA5"
    / "ERA5_weather_regressors_4h_central_9_15_extended_rich.csv"
)
WEATHER_COLUMNS_CSV = (
    ROOT
    / "02_Weather_data_ERA5"
    / "ERA5_weather_regressors_4h_central_9_15_extended_rich_columns.csv"
)

# Full hourly sources used only for the sequential long panel.
HIVE_HOURLY_CSV = ROOT / "01_Preliminaries" / "hourly_dataframe_new.csv"
WEATHER_HOURLY_CSV = (
    ROOT / "02_Weather_data_ERA5" / "ERA5_interpolated_to_hive_locations.csv"
)

TABULAR_OUTPUT_CSV = ROOT / "03_Merging" / "tabular_model_dataset.csv"
TABULAR_FEATURES_CSV = ROOT / "03_Merging" / "tabular_model_features.csv"
SEQUENTIAL_OUTPUT_CSV = ROOT / "03_Merging" / "sequential_model_dataset.csv"
SEQUENTIAL_FEATURES_CSV = ROOT / "03_Merging" / "sequential_model_features.csv"

HIVE_COL = "hive_id"
TIME_COL = "ts_hour"
LAT_COL = "latitude"
LON_COL = "longitude"
TARGET_COL = "y_delta_w_sum_h4_central_9_15_until19"

FORECAST_HOURS = list(range(9, 16))
HORIZON_HOURS = 4
DAYTIME_END_HOUR = 19
SEQUENCE_LENGTH = 25


# -----------------------------
# Final feature definitions
# -----------------------------

TABULAR_HIVE_REGIMES = [
    "rolling_high_recent_activity_regime",
    "rolling_low_recent_activity_regime",
    "recent_net_gain_regime",
    "recent_net_loss_regime",
]
TABULAR_WEATHER_REGIMES = [
    "weather_dry_regime",
    "weather_solar_good_range_regime",
    "weather_temp_good_range_regime",
]

# These are raw hourly channels. They are not pre-expanded into lag columns.
SEQUENTIAL_HIVE = ["delta_w", "abs_delta_w", "hour_sin", "hour_cos"]
STATIC_HIVE = [LAT_COL, LON_COL]
SEQUENTIAL_WEATHER = [
    "temp_c",
    "rain_mm",
    "solar_wm2",
    "dewpoint_c",
    "surface_pressure_hpa",
]


def read_dictionary(path):
    """Read an upstream feature list."""
    dictionary = pd.read_csv(path).dropna(subset=["model_group", "feature"])
    dictionary["model_group"] = dictionary["model_group"].astype(str)
    dictionary["feature"] = dictionary["feature"].astype(str)
    return dictionary.drop_duplicates().reset_index(drop=True)


def group_features(dictionary, group):
    """Return the ordered variables belonging to one feature group."""
    features = dictionary.loc[dictionary["model_group"].eq(group), "feature"].tolist()
    if not features:
        raise RuntimeError(f"Feature dictionary does not define {group}.")
    return list(dict.fromkeys(features))


def complete_sequence_origin_keys(frame, temporal_features, static_features):
    """Return origins with a complete exact-hour history from t-24 to t."""
    groups = frame.groupby(HIVE_COL, sort=False)
    complete = (
        frame[TARGET_COL].notna()
        & frame["hour"].isin(FORECAST_HOURS)
        & frame[static_features].notna().all(axis=1)
    )

    for lag in range(SEQUENCE_LENGTH):
        if lag == 0:
            history = frame[temporal_features]
            exact_hour = pd.Series(True, index=frame.index)
        else:
            past_time = groups[TIME_COL].shift(lag)
            exact_hour = frame[TIME_COL].sub(past_time).eq(
                pd.Timedelta(hours=lag)
            )
            history = groups[temporal_features].shift(lag)
        complete &= exact_hour & history.notna().all(axis=1)

    return pd.MultiIndex.from_frame(
        frame.loc[complete, [HIVE_COL, TIME_COL]]
    )


# ============================================================
# 1. TABULAR DATASET: engineered variables at forecast origins
# ============================================================

hive = pd.read_csv(HIVE_FEATURES_CSV, low_memory=False)
weather = pd.read_csv(WEATHER_FEATURES_CSV, low_memory=False)

for name, frame in [("hive", hive), ("weather", weather)]:
    frame[HIVE_COL] = frame[HIVE_COL].astype("string").str.strip()
    frame[TIME_COL] = pd.to_datetime(frame[TIME_COL], errors="coerce")
    frame.dropna(subset=[HIVE_COL, TIME_COL], inplace=True)
    if frame.duplicated([HIVE_COL, TIME_COL]).any():
        raise RuntimeError(f"{name} feature file has duplicate hive-hour keys.")

hive_dictionary = read_dictionary(HIVE_COLUMNS_CSV)
weather_dictionary = read_dictionary(WEATHER_COLUMNS_CSV)
TABULAR_HIVE = group_features(hive_dictionary, "TABULAR_HIVE")
TABULAR_WEATHER = group_features(weather_dictionary, "TABULAR_WEATHER")

weather_for_tabular = weather.drop(columns=[LAT_COL, LON_COL], errors="ignore")
tabular_merged = hive.merge(
    weather_for_tabular,
    on=[HIVE_COL, TIME_COL],
    how="inner",
    validate="one_to_one",
)

# Regime indicators are calibrated later from each training window. These
# source variables therefore remain in the dataset even when not direct inputs.
regime_source_columns = [
    "recent_abs_delta_sum_4h",
    "recent_delta_sum_4h",
    "rain_mm_sum_4h",
    "solar_wm2_sum_4h",
    "temp_c_mean_4h",
    "pressure_change_4h",
]

identifier_columns = [
    HIVE_COL,
    TIME_COL,
    "date",
    "hour",
    LAT_COL,
    LON_COL,
    TARGET_COL,
    "target_n_future_hours",
    "target_start_hour",
    "target_end_hour",
]
tabular_model_columns = list(
    dict.fromkeys(TABULAR_HIVE + TABULAR_WEATHER + regime_source_columns)
)
missing_tabular = [
    column
    for column in identifier_columns + tabular_model_columns
    if column not in tabular_merged.columns
]
if missing_tabular:
    raise RuntimeError(f"Tabular variables missing after merge: {missing_tabular}")

tabular_data = tabular_merged[
    list(dict.fromkeys(identifier_columns + tabular_model_columns))
].copy()
tabular_data = tabular_data[
    tabular_data["target_n_future_hours"].eq(HORIZON_HOURS)
    & tabular_data["hour"].isin(FORECAST_HOURS)
    & tabular_data["target_end_hour"].le(DAYTIME_END_HOUR)
].copy()
tabular_data = tabular_data.replace([np.inf, -np.inf], np.nan)
tabular_data = tabular_data.dropna(subset=[TARGET_COL])
tabular_data = tabular_data.sort_values([TIME_COL, HIVE_COL]).reset_index(drop=True)


# ============================================================
# 2. SEQUENTIAL DATASET: full long hourly panel, no lag columns
# ============================================================

hive_hourly = pd.read_csv(HIVE_HOURLY_CSV, low_memory=False)
weather_hourly = pd.read_csv(WEATHER_HOURLY_CSV, low_memory=False)

for frame in [hive_hourly, weather_hourly]:
    frame[HIVE_COL] = frame[HIVE_COL].astype("string").str.strip()
    frame[TIME_COL] = pd.to_datetime(frame[TIME_COL], errors="coerce")
    frame.dropna(subset=[HIVE_COL, TIME_COL], inplace=True)
    frame.drop_duplicates([HIVE_COL, TIME_COL], keep="first", inplace=True)

hive_hourly["date"] = pd.to_datetime(hive_hourly["date"], errors="coerce").dt.normalize()
hive_hourly["hour"] = pd.to_numeric(hive_hourly["hour"], errors="coerce")
hive_hourly["delta_w"] = pd.to_numeric(hive_hourly["delta_w"], errors="coerce")
hive_hourly["abs_delta_w"] = hive_hourly["delta_w"].abs()
hive_hourly["hour_sin"] = np.sin(2 * np.pi * hive_hourly["hour"] / 24)
hive_hourly["hour_cos"] = np.cos(2 * np.pi * hive_hourly["hour"] / 24)

# Convert the five selected ERA5 series into readable physical units.
weather_hourly["temp_c"] = (
    pd.to_numeric(weather_hourly["temperature2meter_ERA"], errors="coerce") - 273.15
)
weather_hourly["dewpoint_c"] = (
    pd.to_numeric(weather_hourly["dewpoint2meter_ERA"], errors="coerce") - 273.15
)
weather_hourly["surface_pressure_hpa"] = (
    pd.to_numeric(weather_hourly["surfacepressure_ERA"], errors="coerce") / 100.0
)
weather_hourly["rain_mm"] = (
    pd.to_numeric(weather_hourly["totalprecipitation_ERA"], errors="coerce") * 1000.0
)
weather_hourly["solar_wm2"] = (
    pd.to_numeric(
        weather_hourly["surfacesolarradiationdownwards_ERA"], errors="coerce"
    )
    / 3600.0
)

weather_long_columns = [HIVE_COL, TIME_COL] + SEQUENTIAL_WEATHER
sequential_long = hive_hourly.merge(
    weather_hourly[weather_long_columns],
    on=[HIVE_COL, TIME_COL],
    how="inner",
    validate="one_to_one",
)

# Attach labels only where a valid four-hour forecast target exists. Other
# hourly rows remain available solely as past context for later tensor building.
target_columns = [
    HIVE_COL,
    TIME_COL,
    TARGET_COL,
    "target_n_future_hours",
    "target_start_hour",
    "target_end_hour",
]
targets = hive[target_columns].copy()
sequential_long = sequential_long.merge(
    targets,
    on=[HIVE_COL, TIME_COL],
    how="left",
    validate="one_to_one",
)

sequential_columns = list(
    dict.fromkeys(
        [
            HIVE_COL,
            TIME_COL,
            "date",
            "hour",
            LAT_COL,
            LON_COL,
            TARGET_COL,
            "target_n_future_hours",
            "target_start_hour",
            "target_end_hour",
        ]
        + SEQUENTIAL_HIVE
        + SEQUENTIAL_WEATHER
    )
)
sequential_data = sequential_long[sequential_columns].copy()
sequential_data = sequential_data.replace([np.inf, -np.inf], np.nan)
sequential_data = sequential_data.sort_values([TIME_COL, HIVE_COL]).reset_index(drop=True)

# Dataset-level checks: all hours are retained and no prebuilt lag columns exist.
observed_hours = sorted(sequential_data["hour"].dropna().astype(int).unique().tolist())
if observed_hours != list(range(24)):
    raise RuntimeError(f"Sequential hourly panel contains hours {observed_hours}.")
lag_columns = [column for column in sequential_data.columns if "_seq_lag" in column]
if lag_columns:
    raise RuntimeError(f"Sequential data still contains prebuilt lags: {lag_columns[:5]}")
if sequential_data.duplicated([HIVE_COL, TIME_COL]).any():
    raise RuntimeError("Sequential hourly panel has duplicate hive-hour keys.")

# First verify that the two branches carry the same target labels. Then retain
# the common complete-case origins required by every model architecture. This
# keeps all later forecast comparisons on exactly the same hive-hour sample.
initial_sequential_origins = sequential_data.dropna(subset=[TARGET_COL]).copy()
left_keys = tabular_data[[HIVE_COL, TIME_COL]].reset_index(drop=True)
right_keys = initial_sequential_origins[[HIVE_COL, TIME_COL]].reset_index(drop=True)
if not left_keys.equals(right_keys):
    raise RuntimeError("Initial tabular and sequential target origins do not match.")

tabular_required = list(
    dict.fromkeys(
        TABULAR_HIVE
        + TABULAR_WEATHER
        + regime_source_columns
        + [TARGET_COL]
    )
)
tabular_complete = tabular_data[tabular_required].notna().all(axis=1)
tabular_complete_keys = pd.MultiIndex.from_frame(
    tabular_data.loc[tabular_complete, [HIVE_COL, TIME_COL]]
)
sequence_complete_keys = complete_sequence_origin_keys(
    sequential_data,
    SEQUENTIAL_HIVE + SEQUENTIAL_WEATHER,
    STATIC_HIVE,
)
common_complete_keys = tabular_complete_keys.intersection(sequence_complete_keys)
if common_complete_keys.empty:
    raise RuntimeError("No common complete forecast origins remain.")

tabular_keys = pd.MultiIndex.from_frame(tabular_data[[HIVE_COL, TIME_COL]])
tabular_data = tabular_data.loc[tabular_keys.isin(common_complete_keys)].copy()

sequential_keys = pd.MultiIndex.from_frame(sequential_data[[HIVE_COL, TIME_COL]])
remove_label = (
    sequential_data[TARGET_COL].notna()
    & ~sequential_keys.isin(common_complete_keys)
)
target_metadata = [
    TARGET_COL,
    "target_n_future_hours",
    "target_start_hour",
    "target_end_hour",
]
sequential_data.loc[remove_label, target_metadata] = np.nan

tabular_data = tabular_data.sort_values([TIME_COL, HIVE_COL]).reset_index(drop=True)
sequential_origins = (
    sequential_data.dropna(subset=[TARGET_COL])
    .sort_values([TIME_COL, HIVE_COL])
    .reset_index(drop=True)
)
left = tabular_data[[HIVE_COL, TIME_COL, TARGET_COL]].reset_index(drop=True)
right = sequential_origins[[HIVE_COL, TIME_COL, TARGET_COL]].reset_index(drop=True)
if not left[[HIVE_COL, TIME_COL]].equals(right[[HIVE_COL, TIME_COL]]):
    raise RuntimeError("Final tabular and sequential origin keys do not match.")
if not np.allclose(left[TARGET_COL], right[TARGET_COL]):
    raise RuntimeError("Final tabular and sequential targets do not match.")

removed_origins = len(initial_sequential_origins) - len(sequential_origins)
print(
    f"Common complete forecast origins: {len(sequential_origins):,} "
    f"({removed_origins:,} incomplete origins removed)"
)
 

# ============================================================
# Diagnostic: forecast origins removed by the +/-1.5 kg rule
# ============================================================
# An origin t needs delta_w on every hour from t-24 to t+4. It counts as
# removed by the rule when a flagged change (delta_outlier, set in
# 01_Prefiltering_dataset.py) falls in [t-24, t+4] and the origin is not in
# the final common sample. Upper bound: some of these origins could also
# lack other inputs. Printed only; no output file is changed.

import sys
sys.path.insert(0, str(ROOT / "06_Models"))
from model_config import WINDOWS

flag_col = hive_hourly["delta_outlier"].astype(str).str.lower().eq("true")
flags = (
    hive_hourly.loc[flag_col, [HIVE_COL, TIME_COL]]
    .rename(columns={TIME_COL: "flag_time"})
    .sort_values("flag_time")
)
candidates = hive_hourly.loc[
    hive_hourly["hour"].isin(FORECAST_HOURS), [HIVE_COL, TIME_COL]
].copy()
final_keys = pd.MultiIndex.from_frame(tabular_data[[HIVE_COL, TIME_COL]])
candidates["kept"] = pd.MultiIndex.from_frame(
    candidates[[HIVE_COL, TIME_COL]]
).isin(final_keys)
candidates["span_start"] = candidates[TIME_COL] - pd.Timedelta(hours=SEQUENCE_LENGTH - 1)
candidates = pd.merge_asof(
    candidates.sort_values("span_start"),
    flags,
    left_on="span_start",
    right_on="flag_time",
    by=HIVE_COL,
    direction="forward",
)
span_end = candidates[TIME_COL] + pd.Timedelta(hours=HORIZON_HOURS)
candidates["removed_by_rule"] = (
    candidates["flag_time"].le(span_end).fillna(False) & ~candidates["kept"]
)
origin_day = candidates[TIME_COL].dt.normalize()

print(f"\n[1.5 kg rule] Flagged hourly changes: {int(flag_col.sum()):,}")
for name, (train_start, valid_start, test_start, test_end) in WINDOWS.items():
    samples = {
        "all": origin_day.between(train_start, test_end),
        "train": origin_day.ge(train_start) & origin_day.lt(valid_start),
        "validation": origin_day.ge(valid_start) & origin_day.lt(test_start),
        "test": origin_day.ge(test_start) & origin_day.le(test_end),
    }
    for sample, mask in samples.items():
        kept = int(candidates.loc[mask, "kept"].sum())
        removed = int(candidates.loc[mask, "removed_by_rule"].sum())
        print(
            f"    {name:5s} {sample:10s} kept {kept:6,} | removed by rule "
            f"{removed:5,} | share {100 * removed / (kept + removed):5.2f}%"
        )


# -----------------------------
# Save datasets and dictionaries
# -----------------------------

tabular_groups = {
    "TABULAR_HIVE": TABULAR_HIVE,
    "TABULAR_HIVE_REGIMES": TABULAR_HIVE_REGIMES,
    "TABULAR_WEATHER": TABULAR_WEATHER,
    "TABULAR_WEATHER_REGIMES": TABULAR_WEATHER_REGIMES,
}
sequential_groups = {
    "SEQUENTIAL_HIVE": SEQUENTIAL_HIVE,
    "STATIC_HIVE": STATIC_HIVE,
    "SEQUENTIAL_WEATHER": SEQUENTIAL_WEATHER,
}

TABULAR_OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
tabular_data.to_csv(TABULAR_OUTPUT_CSV, index=False)
sequential_data.to_csv(SEQUENTIAL_OUTPUT_CSV, index=False)

pd.DataFrame(
    [
        {"model_group": group, "feature": feature}
        for group, features in tabular_groups.items()
        for feature in features
    ]
).drop_duplicates().to_csv(TABULAR_FEATURES_CSV, index=False)

pd.DataFrame(
    [
        {"model_group": group, "feature": feature}
        for group, features in sequential_groups.items()
        for feature in features
    ]
).drop_duplicates().to_csv(SEQUENTIAL_FEATURES_CSV, index=False)

print(f"Saved {TABULAR_OUTPUT_CSV}")
print(f"Saved {TABULAR_FEATURES_CSV}")
print(f"Saved {SEQUENTIAL_OUTPUT_CSV}")
print(f"Saved {SEQUENTIAL_FEATURES_CSV}")
print(f"Tabular forecast-origin rows: {len(tabular_data):,}")
print(f"Sequential hourly rows: {len(sequential_data):,}")
print(f"Sequential target origins: {len(sequential_origins):,}")
print(f"Sequential columns: {len(sequential_data.columns)}")
print("Sequential temporal variables: " + ", ".join(SEQUENTIAL_HIVE + SEQUENTIAL_WEATHER))
print("Sequential static variables: " + ", ".join(STATIC_HIVE))
print("Tensor construction is deferred to the sequential model preparation code.")
