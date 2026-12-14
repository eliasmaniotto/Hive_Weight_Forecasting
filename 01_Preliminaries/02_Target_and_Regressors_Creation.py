# -*- coding: utf-8 -*-
"""Create the target and all selected hive regressors.

This is the authoritative hive-feature stage.  It reads the cleaned hourly
panel from ``01_Prefiltering_dataset.py`` and writes the hive half of the final
modeling dataset.  Stage 03 merges this output with the weather-feature output;
it does not recreate these variables.

The script intentionally runs at module scope so its intermediate variables
remain visible in Spyder after execution.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# -----------------------------
# Paths and experiment design
# -----------------------------

ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "01_Preliminaries" / "hourly_dataframe_new.csv"
OUTPUT_CSV = ROOT / "01_Preliminaries" / "hourly_features_target_model.csv"
FEATURE_LIST_CSV = ROOT / "01_Preliminaries" / "hourly_features_target_columns.csv"

HIVE_COL = "hive_id"
TIME_COL = "ts_hour"
DELTA_COL = "delta_w"
LAT_COL = "latitude"
LON_COL = "longitude"
TARGET_COL = "y_delta_w_sum_h4_central_9_15_until19"

FORECAST_HOURS = list(range(9, 16))
HORIZON_HOURS = 4
ACTIVITY_START_HOUR = 7


# -----------------------------
# Selected hive information sets
# -----------------------------

TABULAR_HIVE = [
    "delta_w",
    "delta_w_l1",
    "delta_w_l2",
    "delta_w_l3",
    "delta_w_l24",
    "target_same_hour_l1d",
    "recent_abs_delta_sum_4h",
    "day_delta_sum_since_7",
    "day_abs_delta_sum_since_7",
    "hour_sin",
    "hour_cos",
    LAT_COL,
    LON_COL,
]

# Sequence models receive these raw variables at t-24, ..., t.
SEQUENTIAL_HIVE = [
    "delta_w",
    "abs_delta_w",
    "hour_sin",
    "hour_cos",
]

# Date-specific location enters the neural models once at each forecast origin.
STATIC_HIVE = [
    LAT_COL,
    LON_COL,
]



# -----------------------------
# Read and validate the cleaned hourly hive panel
# -----------------------------


df = pd.read_csv(INPUT_CSV, low_memory=False)

required_input_columns = {
    HIVE_COL,
    TIME_COL,
    "date",
    "hour",
    DELTA_COL,
    LAT_COL,
    LON_COL,
}

missing_input_columns = sorted(required_input_columns - set(df.columns))
if missing_input_columns:
    raise RuntimeError(f"Missing cleaned hive columns: {missing_input_columns}")

df[HIVE_COL] = df[HIVE_COL].astype("string").str.strip()
df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
df["hour"] = df[TIME_COL].dt.hour

for column in [DELTA_COL, LAT_COL, LON_COL]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Preserve rows whose hourly change is missing. They keep the hourly clock
# intact, while the completeness checks below prevent them from entering a
# target, lagged regressor, rolling window, or same-day cumulative history.
df = df.dropna(subset=[HIVE_COL, TIME_COL, LAT_COL, LON_COL])
df = df.drop_duplicates([HIVE_COL, TIME_COL], keep="first")
df = df.sort_values([HIVE_COL, TIME_COL]).reset_index(drop=True)

print(f"Input rows: {len(df):,} | hives: {df[HIVE_COL].nunique()}")
print(f"Hourly rows with missing delta_w retained: {df[DELTA_COL].isna().sum():,}")


# -----------------------------
# Time controls known at the forecast origin
# -----------------------------

df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
df["abs_delta_w"] = df[DELTA_COL].abs()

hive_groups = df.groupby(HIVE_COL, sort=False)


# -----------------------------
# Four-hour future target: delta_w(t+1) + ... + delta_w(t+4)
# -----------------------------

future_columns = []
for horizon in range(1, HORIZON_HOURS + 1):
    future_column = f"future_delta_w_h{horizon}"
    future_time = hive_groups[TIME_COL].shift(-horizon)
    exact_gap = future_time.sub(df[TIME_COL]).eq(pd.Timedelta(hours=horizon))
    df[future_column] = hive_groups[DELTA_COL].shift(-horizon).where(exact_gap)
    future_columns.append(future_column)

df["target_n_future_hours"] = df[future_columns].notna().sum(axis=1)
df[TARGET_COL] = df[future_columns].sum(axis=1, min_count=HORIZON_HOURS)
df["target_start_hour"] = df["hour"] + 1
df["target_end_hour"] = df["hour"] + HORIZON_HOURS


# -----------------------------
# Exact hourly lags
# -----------------------------

for lag in [1, 2, 3, 24]:
    past_time = hive_groups[TIME_COL].shift(lag)
    exact_gap = df[TIME_COL].sub(past_time).eq(pd.Timedelta(hours=lag))
    df[f"delta_w_l{lag}"] = hive_groups[DELTA_COL].shift(lag).where(exact_gap)

past_time = hive_groups[TIME_COL].shift(24)
exact_day_gap = df[TIME_COL].sub(past_time).eq(pd.Timedelta(hours=24))
df["target_same_hour_l1d"] = hive_groups[TARGET_COL].shift(24).where(exact_day_gap)


# -----------------------------
# Recent and same-day activity available at time t
# -----------------------------

complete_recent_window = df[TIME_COL].sub(
    hive_groups[TIME_COL].shift(3)
).eq(pd.Timedelta(hours=3))

df["recent_delta_sum_4h"] = (
    hive_groups[DELTA_COL]
    .rolling(4, min_periods=4)
    .sum()
    .reset_index(level=0, drop=True)
    .where(complete_recent_window)
)
df["recent_abs_delta_sum_4h"] = (
    hive_groups[DELTA_COL]
    .rolling(4, min_periods=4)
    .apply(lambda values: np.abs(values).sum(), raw=True)
    .reset_index(level=0, drop=True)
    .where(complete_recent_window)
)

same_hive_day = [df[HIVE_COL], df["date"]]
after_activity_start = df["hour"] >= ACTIVITY_START_HOUR
expected_observations = (df["hour"] - ACTIVITY_START_HOUR + 1).where(after_activity_start)
valid_activity_delta = after_activity_start & df[DELTA_COL].notna()
valid_observations_since_start = (
    valid_activity_delta.astype(float).groupby(same_hive_day).cumsum()
)
complete_day_history = valid_observations_since_start.eq(expected_observations)

positive_delta = df[DELTA_COL].clip(lower=0)
negative_delta_abs = -df[DELTA_COL].clip(upper=0)
cumulative_positive = positive_delta.where(after_activity_start, 0).groupby(same_hive_day).cumsum()
cumulative_negative = negative_delta_abs.where(after_activity_start, 0).groupby(same_hive_day).cumsum()

df["day_delta_sum_since_7"] = (cumulative_positive - cumulative_negative).where(
    complete_day_history
)
df["day_abs_delta_sum_since_7"] = (cumulative_positive + cumulative_negative).where(
    complete_day_history
)


# -----------------------------
# Keep forecast origins and write the hive feature contract
# -----------------------------

df = df[df["hour"].isin(FORECAST_HOURS)].copy()
df = df[df["target_n_future_hours"].eq(HORIZON_HOURS)].copy()
df = df.dropna(subset=[TARGET_COL]).copy()

identifier_columns = [
    HIVE_COL,
    TIME_COL,
    LAT_COL,
    LON_COL,
    "date",
    "hour",
    TARGET_COL,
    "target_n_future_hours",
    "target_start_hour",
    "target_end_hour",
]
# The signed recent sum is stored only to construct the gain/loss regimes in
# each training window. It is not an active tabular regressor.
tabular_regime_source_columns = ["recent_delta_sum_4h"]
selected_hive_columns = list(
    dict.fromkeys(
        TABULAR_HIVE
        + tabular_regime_source_columns
        + STATIC_HIVE
    )
)
output_columns = list(dict.fromkeys(identifier_columns + selected_hive_columns))

output = df[output_columns].sort_values([TIME_COL, HIVE_COL]).reset_index(drop=True)
output.to_csv(OUTPUT_CSV, index=False)

feature_groups = {
    "TABULAR_HIVE": TABULAR_HIVE,
    "SEQUENTIAL_HIVE": SEQUENTIAL_HIVE,
    "STATIC_HIVE": STATIC_HIVE,
}
feature_rows = [
    {"model_group": group, "feature": feature}
    for group, features in feature_groups.items()
    for feature in features
]
pd.DataFrame(feature_rows).to_csv(FEATURE_LIST_CSV, index=False)

print(f"Saved {OUTPUT_CSV}")
print(f"Saved {FEATURE_LIST_CSV}")
print(f"Rows: {len(output):,} | hives: {output[HIVE_COL].nunique()}")
print(f"Date range: {output[TIME_COL].min()} -> {output[TIME_COL].max()}")
for group, features in feature_groups.items():
    print(f"{group}: {len(features)} variables")
