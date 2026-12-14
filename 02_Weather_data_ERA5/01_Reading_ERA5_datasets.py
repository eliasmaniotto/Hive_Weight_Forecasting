# -*- coding: utf-8 -*-
"""
Merge ERA5 instant and accumulated NetCDF files into one rectangular grid CSV.

Output
------
ERA5_merged_instant_accum_AprAug_2022.csv
"""

from pathlib import Path

import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT    /  "02_Weather_data_ERA5"
ERA_DIR = OUT_DIR /  "ERA5_Dataset"
OUT_CSV = OUT_DIR /  "ERA5_merged_instant_accum_AprAug_2022.csv"

TIME_COL     = "valid_time"
OUT_TIME_COL = "time"
KEYS         = [TIME_COL, "latitude", "longitude"]

INSTANT_KEEP = ["t2m", "d2m", "sp"]
ACCUM_KEEP = ["tp", "ssrd"]

RENAME = {
    "t2m": "temperature2meter",
    "d2m": "dewpoint2meter",
    "sp": "surfacepressure",
    "tp": "totalprecipitation",
    "ssrd": "surfacesolarradiationdownwards",
}


def file_period(path):
    ds = xr.open_dataset(path, engine="h5netcdf")
    times = pd.to_datetime(ds[TIME_COL].values.reshape(-1)).sort_values()
    ds.close()
    return times[0], times[-1]


def netcdf_to_frame(path, keep):
    ds = xr.open_dataset(path, engine="h5netcdf")

    missing = [col for col in keep if col not in ds.data_vars]
    if missing:
        ds.close()
        raise KeyError(f"{path.name} is missing ERA5 variables: {', '.join(missing)}")

    out = ds[keep].to_dataframe().reset_index().rename(columns=RENAME)
    ds.close()

    weather_cols = list(dict.fromkeys(RENAME[c] for c in keep))
    out = out[KEYS + weather_cols].copy()

    # Metadata coordinates can create duplicate grid rows; average them away.
    if out.duplicated(KEYS).any():
        out = out.groupby(KEYS, as_index=False).mean(numeric_only=True)

    return out


def group_by_period(paths):
    """Group complementary NetCDF files that cover the same dates."""
    grouped = {}
    for path in paths:
        grouped.setdefault(file_period(path), []).append(path)
    return grouped


def accumulated_to_frame(paths):
    """Combine tp and ssrd even when they are stored in separate files."""
    frames = []
    variables_found = set()

    for path in paths:
        ds = xr.open_dataset(path, engine="h5netcdf")
        available = [
            col for col in ACCUM_KEEP
            if col in ds.data_vars and col not in variables_found
        ]
        ds.close()

        if available:
            frames.append(netcdf_to_frame(path, available))
            variables_found.update(available)

    missing = [col for col in ACCUM_KEEP if col not in variables_found]
    if missing:
        names = ", ".join(path.name for path in paths)
        raise KeyError(f"Accumulated files [{names}] are missing: {', '.join(missing)}")

    combined = frames[0]
    for frame in frames[1:]:
        combined = combined.merge(frame, on=KEYS, how="inner")
    return combined


instant_files = sorted(ERA_DIR.glob("*instant_*.nc"))
accum_files = sorted(ERA_DIR.glob("*accum_*.nc"))

if not instant_files:
    raise FileNotFoundError(f"No instant files found in {ERA_DIR}")
if not accum_files:
    raise FileNotFoundError(f"No accumulated files found in {ERA_DIR}")

instant_by_period = {file_period(path): path for path in instant_files}
accum_by_period = group_by_period(accum_files)
common_periods = sorted(set(instant_by_period).intersection(accum_by_period))

if not common_periods:
    raise RuntimeError("No matching instant/accumulated ERA5 periods found.")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
total_rows = 0

for i, period in enumerate(common_periods):
    instant_path = instant_by_period[period]
    accum_paths = accum_by_period[period]

    instant = netcdf_to_frame(instant_path, INSTANT_KEEP)
    accum = accumulated_to_frame(accum_paths)

    merged = instant.merge(accum, on=KEYS, how="inner")
    merged = merged.rename(columns={TIME_COL: OUT_TIME_COL})
    merged = merged.sort_values([OUT_TIME_COL, "latitude", "longitude"])

    merged.to_csv(
        OUT_CSV,
        index=False,
        mode="w" if i == 0 else "a",
        header=(i == 0),
    )

    total_rows += len(merged)
    sources = ", ".join(path.name for path in accum_paths)
    print(f"{period[0]} -> {period[1]} | rows: {len(merged):,} | accumulated: {sources}")

print(f"Saved {OUT_CSV}")
print(f"Total rows: {total_rows:,}")
