# -*- coding: utf-8 -*-
"""Create all selected weather regressors from ERA5 at hive locations.

Only weather observed at or before forecast origin t is used.  This is the
authoritative weather-feature stage; stage 03 only merges its output with the
hive-feature output.

The script intentionally runs at module scope so intermediate variables remain
available in Spyder after execution.
"""

from pathlib import Path

import pandas as pd


# -----------------------------
# Paths and selected information sets
# -----------------------------

ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "02_Weather_data_ERA5" / "ERA5_interpolated_to_hive_locations.csv"
OUTPUT_CSV = (
    ROOT
    / "02_Weather_data_ERA5"
    / "ERA5_weather_regressors_4h_central_9_15_extended_rich.csv"
)
FEATURE_LIST_CSV = (
    ROOT
    / "02_Weather_data_ERA5"
    / "ERA5_weather_regressors_4h_central_9_15_extended_rich_columns.csv"
)

HIVE_COL = "hive_id"
TIME_COL = "ts_hour"
LAT_COL = "latitude"
LON_COL = "longitude"

FORECAST_HOURS = list(range(9, 16))

TABULAR_WEATHER = [
    "temp_c_mean_4h",
    "rain_mm_sum_4h",
    "solar_wm2_sum_4h",
    "dewpoint_c_mean_4h",
    "pressure_change_4h",
]
SEQUENTIAL_WEATHER = [
    "temp_c",
    "rain_mm",
    "solar_wm2",
    "dewpoint_c",
    "surface_pressure_hpa",
]


# -----------------------------
# Read and validate interpolated ERA5 data
# -----------------------------

raw_weather_columns = {
    "temperature2meter_ERA",
    "dewpoint2meter_ERA",
    "surfacepressure_ERA",
    "totalprecipitation_ERA",
    "surfacesolarradiationdownwards_ERA",
}
required_input_columns = {
    HIVE_COL,
    TIME_COL,
    LAT_COL,
    LON_COL,
} | raw_weather_columns

df = pd.read_csv(INPUT_CSV, low_memory=False)
missing_input_columns = sorted(required_input_columns - set(df.columns))
if missing_input_columns:
    raise RuntimeError(f"Missing interpolated ERA5 columns: {missing_input_columns}")

df[HIVE_COL] = df[HIVE_COL].astype("string").str.strip()
df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
df[LAT_COL] = pd.to_numeric(df[LAT_COL], errors="coerce")
df[LON_COL] = pd.to_numeric(df[LON_COL], errors="coerce")
df = df.dropna(subset=[HIVE_COL, TIME_COL, LAT_COL, LON_COL])
df = df.drop_duplicates([HIVE_COL, TIME_COL], keep="first")
df = df.sort_values([HIVE_COL, TIME_COL]).reset_index(drop=True)

df["date"] = df[TIME_COL].dt.normalize()
df["hour"] = df[TIME_COL].dt.hour


# -----------------------------
# Convert ERA5 variables to physical units
# -----------------------------

df["temp_c"] = pd.to_numeric(df["temperature2meter_ERA"], errors="coerce") - 273.15
df["dewpoint_c"] = (
    pd.to_numeric(
        df["dewpoint2meter_ERA"],
        errors="coerce",
    )
    - 273.15
)
if not pd.api.types.is_numeric_dtype(df["dewpoint_c"]):
    raise RuntimeError("dewpoint_c must be numeric after conversion from Kelvin.")
df["surface_pressure_hpa"] = (
    pd.to_numeric(df["surfacepressure_ERA"], errors="coerce") / 100.0
)

df["rain_mm"] = pd.to_numeric(df["totalprecipitation_ERA"], errors="coerce") * 1000.0
df["solar_wm2"] = (
    pd.to_numeric(df["surfacesolarradiationdownwards_ERA"], errors="coerce") / 3600.0
)

weather_groups = df.groupby(HIVE_COL, sort=False)


# -----------------------------
# Recent four-hour summaries: t-3, t-2, t-1, t
# -----------------------------

complete_recent_window = df[TIME_COL].sub(
    weather_groups[TIME_COL].shift(3)
).eq(pd.Timedelta(hours=3))

for source, output_name, operation in [
    ("temp_c", "temp_c_mean_4h", "mean"),
    ("rain_mm", "rain_mm_sum_4h", "sum"),
    ("solar_wm2", "solar_wm2_sum_4h", "sum"),
    ("dewpoint_c", "dewpoint_c_mean_4h", "mean"),
]:
    rolling = weather_groups[source].rolling(4, min_periods=4)
    values = rolling.mean() if operation == "mean" else rolling.sum()
    df[output_name] = values.reset_index(level=0, drop=True).where(complete_recent_window)

pressure_three_hours_ago = weather_groups["surface_pressure_hpa"].shift(3)
df["pressure_change_4h"] = (
    df["surface_pressure_hpa"] - pressure_three_hours_ago
).where(complete_recent_window)


# -----------------------------
# Keep forecast origins and write the weather feature contract
# -----------------------------

df = df[df["hour"].isin(FORECAST_HOURS)].copy()
identifier_columns = [
    HIVE_COL,
    TIME_COL,
    LAT_COL,
    LON_COL,
]
selected_weather_columns = TABULAR_WEATHER
output = (
    df[identifier_columns + selected_weather_columns]
    .sort_values([TIME_COL, HIVE_COL])
    .reset_index(drop=True)
)
if output.duplicated([HIVE_COL, TIME_COL]).any():
    raise RuntimeError("Final weather features contain duplicate hive-hour keys.")
if any("vpd" in column.lower() for column in output.columns):
    raise RuntimeError("The final weather feature dataset still contains a VPD column.")
output.to_csv(OUTPUT_CSV, index=False)

feature_groups = {
    "TABULAR_WEATHER": TABULAR_WEATHER,
    "SEQUENTIAL_WEATHER": SEQUENTIAL_WEATHER,
}
feature_rows = [
    {"model_group": group, "feature": feature}
    for group, features in feature_groups.items()
    for feature in features
]
feature_dictionary = pd.DataFrame(feature_rows)
if feature_dictionary["feature"].str.contains("vpd", case=False).any():
    raise RuntimeError("The weather feature contract still contains a VPD feature.")
feature_dictionary.to_csv(FEATURE_LIST_CSV, index=False)

print(f"Saved {OUTPUT_CSV}")
print(f"Saved {FEATURE_LIST_CSV}")
print(f"Rows: {len(output):,} | hives: {output[HIVE_COL].nunique()}")
for group, features in feature_groups.items():
    print(f"{group}: {len(features)} variables")
