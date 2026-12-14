# -*- coding: utf-8 -*-
"""
Interpolate the ERA5 rectangular grid to date-specific hive locations.

Output
------
ERA5_interpolated_to_hive_locations.csv

The interpolation is linear, with nearest-neighbor fallback for edge cases.
"""

from pathlib import Path

import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parents[1]

HIVE_CSV = ROOT / "01_Preliminaries" / "hourly_dataframe_new.csv"
ERA_GRID_CSV = ROOT / "02_Weather_data_ERA5" / "ERA5_merged_instant_accum_AprAug_2022.csv"
OUT_CSV = ROOT / "02_Weather_data_ERA5" / "ERA5_interpolated_to_hive_locations.csv"

HIVE_COL  = "hive_id"
TIME_COL  = "ts_hour"
LAT_COL   = "latitude"
LON_COL   = "longitude"
INTERPOLATION_BATCH_SIZE = 25_000


# -----------------------------
# Hive-hour locations
# -----------------------------

hives           = pd.read_csv(HIVE_CSV, low_memory=False)
hives[HIVE_COL] = hives[HIVE_COL].astype("string").str.strip()
hives[TIME_COL] = pd.to_datetime(hives[TIME_COL], errors="coerce")
hives[LAT_COL]  = pd.to_numeric(hives[LAT_COL], errors="coerce")
hives[LON_COL]  = pd.to_numeric(hives[LON_COL], errors="coerce")

hive_points = (
    hives[[HIVE_COL, TIME_COL, LAT_COL, LON_COL]]
    .dropna()
    .drop_duplicates([HIVE_COL, TIME_COL])
    .sort_values([TIME_COL, HIVE_COL])
    .reset_index(drop=True)
)

if hive_points.empty:
    raise RuntimeError("No hive locations available.")
if hive_points.duplicated([HIVE_COL, TIME_COL]).any():
    raise RuntimeError("Hive input contains duplicate hive-hour locations.")


# -----------------------------
# ERA5 grid
# -----------------------------

era = pd.read_csv(ERA_GRID_CSV, low_memory=False)
era = era.rename(columns={"valid_time": TIME_COL, "time": TIME_COL})

era[TIME_COL] = pd.to_datetime(era[TIME_COL], errors="coerce")
era[LAT_COL]  = pd.to_numeric(era[LAT_COL], errors="coerce")
era[LON_COL]  = pd.to_numeric(era[LON_COL], errors="coerce")
era           = era.dropna(subset=[TIME_COL, LAT_COL, LON_COL]).copy()

metadata_cols = {"number", "expver", "number_x", "number_y", "expver_x", "expver_y"}
non_weather_cols = {TIME_COL, LAT_COL, LON_COL, "date", "hour"}.union(metadata_cols)
weather_cols = [c for c in era.columns if c not in non_weather_cols]

for col in weather_cols:
    era[col] = pd.to_numeric(era[col], errors="coerce")

era = (
    era[[TIME_COL, LAT_COL, LON_COL] + weather_cols]
    .groupby([TIME_COL, LAT_COL, LON_COL], as_index=False)
    .mean()
    .sort_values([TIME_COL, LAT_COL, LON_COL])
)

ds = era.set_index([TIME_COL, LAT_COL, LON_COL]).to_xarray()[weather_cols]
ds = ds.sortby(TIME_COL).sortby(LAT_COL).sortby(LON_COL)


# -----------------------------
# Interpolate to each observed hive-hour point
# -----------------------------

rename = {col: col if col.endswith("_ERA") else f"{col}_ERA" for col in weather_cols}
available_times = pd.Index(pd.to_datetime(ds[TIME_COL].values))
missing_time_count = int((~hive_points[TIME_COL].isin(available_times)).sum())
if missing_time_count:
    raise RuntimeError(
        f"ERA5 does not contain {missing_time_count:,} requested hive timestamps."
    )

chunks = []
for start in range(0, len(hive_points), INTERPOLATION_BATCH_SIZE):
    stop = min(start + INTERPOLATION_BATCH_SIZE, len(hive_points))
    points = hive_points.iloc[start:stop].reset_index(drop=True)
    observation = pd.RangeIndex(len(points), name="observation")

    point_time = xr.DataArray(
        points[TIME_COL].to_numpy(dtype="datetime64[ns]"),
        dims="observation",
        coords={"observation": observation},
    )
    point_latitude = xr.DataArray(
        points[LAT_COL].to_numpy(float),
        dims="observation",
        coords={"observation": observation},
    )
    point_longitude = xr.DataArray(
        points[LON_COL].to_numpy(float),
        dims="observation",
        coords={"observation": observation},
    )

    coordinates = {
        TIME_COL: point_time,
        LAT_COL: point_latitude,
        LON_COL: point_longitude,
    }
    linear = ds.interp(coordinates, method="linear")
    nearest = ds.interp(coordinates, method="nearest")
    interpolated = linear.fillna(nearest)

    chunk = points.copy()
    for source, destination in rename.items():
        chunk[destination] = interpolated[source].to_numpy()
    chunks.append(chunk)
    print(f"Interpolated hive-hour rows: {stop:,}/{len(hive_points):,}")

out = pd.concat(chunks, ignore_index=True)
out = out[
    [
        HIVE_COL,
        TIME_COL,
        LAT_COL,
        LON_COL,
    ]
    + list(rename.values())
]
out = out.sort_values([HIVE_COL, TIME_COL]).reset_index(drop=True)

if out.duplicated([HIVE_COL, TIME_COL]).any():
    raise RuntimeError("Interpolated weather contains duplicate hive-hour rows.")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT_CSV, index=False)

print(f"Saved {OUT_CSV}")
print(f"Rows: {len(out):,} | hives: {out[HIVE_COL].nunique()} | weather variables: {len(weather_cols)}")
