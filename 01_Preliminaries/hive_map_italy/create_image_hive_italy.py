"""Create the Italy hive-location map, using the saved coordinates by default.

Run after 01_Prefiltering_dataset.py. If no coordinate CSV exists, create one
from the cleaned hourly panel; --overwrite explicitly rebuilds existing values.
Coordinates are arithmetic means over retained hourly observations (April-August
in the current dataset). Every retained hour has equal weight within its hive.
They summarize locations for the map only: they are not forecasting inputs and
need not be an actual visited location for a hive that moves.

The saved map CSV may contain legacy coordinates; these are reused unchanged
unless --overwrite is supplied. Use --coordinates-only to build or verify the
CSV without drawing, or --output PATH for a separate coordinate file.
"""

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
INPUT_CSV = HERE.parent / "hourly_dataframe_new.csv"
OUTPUT_CSV = HERE / "hive_average_coordinates.csv"
OUTPUT_FIGURE = HERE / "nature_italy_hive_map.pdf"
INPUT_COLUMNS = ["hive_id", "ts_hour", "latitude", "longitude"]
OUTPUT_COLUMNS = ["hive_id", "average_latitude", "average_longitude"]


def average_coordinates(frame):
    """Validate unique hive-hours and average their coordinate pairs by hive."""
    frame = frame[INPUT_COLUMNS].copy()
    frame["hive_id"] = frame["hive_id"].astype("string").str.strip()
    frame["ts_hour"] = pd.to_datetime(frame["ts_hour"], errors="raise")
    for column in ("latitude", "longitude"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if frame.empty or frame.isna().any().any() or frame.hive_id.eq("").any():
        raise ValueError("The cleaned input must contain nonmissing hive IDs, times and coordinates.")
    if not frame.ts_hour.eq(frame.ts_hour.dt.floor("h")).all():
        raise ValueError("Expected hourly timestamps from the cleaned panel.")
    if frame.duplicated(["hive_id", "ts_hour"]).any():
        raise ValueError("Duplicate hive-hours would incorrectly weight map coordinates.")
    if not np.isfinite(frame[["latitude", "longitude"]].to_numpy()).all():
        raise ValueError("Coordinates must be finite.")
    if not (frame.latitude.between(-90, 90) & frame.longitude.between(-180, 180)).all():
        raise ValueError("Expected latitude/longitude in geographic degrees.")
    return frame.groupby("hive_id", as_index=False, sort=True).agg(
        average_latitude=("latitude", "mean"),
        average_longitude=("longitude", "mean"),
    )


def draw_map(coordinates, figure):
    subprocess.run(
        [sys.executable, "-B", str(HERE / "Printing_Image_Italy.py"),
         str(coordinates), "--output", str(figure)],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_CSV)
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--figure-output", type=Path, default=OUTPUT_FIGURE)
    parser.add_argument("--overwrite", action="store_true", help="Rebuild existing coordinates from the cleaned panel.")
    parser.add_argument("--coordinates-only", action="store_true", help="Build or verify coordinates without drawing the map.")
    args = parser.parse_args()
    source, destination = args.input.resolve(), args.output.resolve()
    if source == destination:
        parser.error("The map output must not overwrite the cleaned hourly input.")
    figure = args.figure_output.resolve()
    if figure in (source, destination):
        parser.error("The figure must not overwrite the hourly input or coordinate CSV.")
    if destination.exists() and not args.overwrite and not args.coordinates_only:
        print(f"Using saved map coordinates unchanged: {destination}")
        draw_map(destination, figure)
        return
    frame = pd.read_csv(source, usecols=INPUT_COLUMNS, dtype={"hive_id": "string"})
    coordinates = average_coordinates(frame)
    if destination.exists() and not args.overwrite:
        existing = pd.read_csv(destination, dtype={"hive_id": "string"})
        if list(existing.columns) == OUTPUT_COLUMNS:
            existing = existing.sort_values("hive_id").reset_index(drop=True)
            same_ids = existing.hive_id.equals(coordinates.hive_id)
            if same_ids and np.allclose(existing.iloc[:, 1:], coordinates.iloc[:, 1:], rtol=0, atol=1e-12):
                print(f"Already current: {len(coordinates)} hives in {destination}")
                return
        parser.error(
            f"Existing coordinates differ: {destination}. Nothing changed. "
            "Use --overwrite to replace them, or --output PATH to save a separate preview."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    coordinates.to_csv(temporary, index=False)
    temporary.replace(destination)
    print(f"Saved {len(coordinates)} hive locations from {len(frame):,} retained hourly observations.")
    print(f"Map input: {destination}")
    if not args.coordinates_only:
        draw_map(destination, figure)


if __name__ == "__main__":
    main()
