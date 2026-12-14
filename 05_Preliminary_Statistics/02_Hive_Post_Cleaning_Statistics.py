# -*- coding: utf-8 -*-
"""Report statistics for the final cleaned hourly hive panel.

This script is read-only: it does not repeat or modify the cleaning pipeline.
Run 01_Preliminaries/01_Prefiltering_dataset.py before running this file.

Integrity checks (unparseable timestamps, duplicate hive-hours, outliers that
still carry a weight change) raise an error instead of being reported, because
every statistic below assumes they hold.

Location distances are straight-line distances between successive valid
coordinates within each hive. They may include GPS noise and gaps in coverage;
their sum is not a measurement of actual travel distance. Coordinates outside
the valid range, or exactly (0, 0), are treated as missing. Distinct locations
are counted after rounding to LOCATION_DECIMALS decimals, so GPS jitter below
that resolution is not counted as a change.

"Hive-days with 24 rows" assumes hourly timestamps without DST transitions.
If timestamps are local time, DST days legitimately have 23 or 25 hours; the
time zone of ts_hour is reported in the summary table.

Pooled descriptives weight each hive by its number of rows. Per-hive
descriptives (one value per hive) are reported alongside them.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "01_Preliminaries" / "hourly_dataframe_new.csv"
OUTPUT_DIR = ROOT / "05_Preliminary_Statistics" / "outputs"

EARTH_RADIUS_KM = 6371.0088  # mean Earth radius
LOCATION_DECIMALS = 4  # about 11 m in latitude
RELOCATION_THRESHOLD_KM = 1.0

REQUIRED_COLUMNS = {
    "hive_id",
    "date",
    "ts_hour",
    "w_filled",
    "delta_w",
    "delta_outlier",
    "latitude",
    "longitude",
}


def format_value(value):
    """Format a summary value for LaTeX output."""
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else f"{value:,.2f}"
    return str(value)


def save_table(table, filename, latex_table=None):
    """Save a table as CSV (raw values) and optionally as LaTeX."""
    table.to_csv(OUTPUT_DIR / f"{filename}.csv", index=False)
    if latex_table is not None:
        latex_text = latex_table.to_latex(index=False, escape=True, float_format="%.4f")
        (OUTPUT_DIR / f"{filename}.tex").write_text(latex_text, encoding="utf-8")


def describe(label, values):
    """Return one row of descriptive statistics."""
    return {
        "variable": label,
        "n": int(values.notna().sum()),
        "mean": values.mean(),
        "sd": values.std(),
        "min": values.min(),
        "p25": values.quantile(0.25),
        "median": values.median(),
        "p75": values.quantile(0.75),
        "max": values.max(),
    }


def load_and_validate():
    """Load the cleaned panel and enforce the integrity assumptions."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Cleaned hive dataset not found: {INPUT_CSV}\n"
            "Run 01_Preliminaries/01_Prefiltering_dataset.py first."
        )

    frame = pd.read_csv(INPUT_CSV, dtype={"hive_id": "string"})
    missing_columns = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing_columns:
        raise RuntimeError(f"Missing required columns: {missing_columns}")

    if frame["hive_id"].isna().any():
        raise RuntimeError(f"{int(frame['hive_id'].isna().sum())} rows have no hive_id.")

    for column in ["date", "ts_hour"]:
        parsed = pd.to_datetime(frame[column], errors="coerce")
        n_bad = int(parsed.isna().sum())
        if n_bad:
            raise RuntimeError(f"{n_bad} rows have a missing or unparseable '{column}'.")
        if not pd.api.types.is_datetime64_any_dtype(parsed):
            raise RuntimeError(
                f"'{column}' did not parse to a datetime dtype "
                "(mixed UTC offsets?). Normalise time zones in the cleaning step."
            )
        frame[column] = parsed

    for column in ["w_filled", "delta_w", "latitude", "longitude"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["delta_outlier"] = frame["delta_outlier"].astype("boolean").fillna(False).astype(bool)

    n_duplicates = int(frame.duplicated(["hive_id", "ts_hour"]).sum())
    if n_duplicates:
        raise RuntimeError(f"{n_duplicates} duplicate hive-hour rows in the cleaned panel.")

    n_overlap = int(frame.loc[frame["delta_outlier"], "delta_w"].notna().sum())
    if n_overlap:
        raise RuntimeError(
            f"{n_overlap} rows are flagged as outliers but still have a delta_w value; "
            "outlier and usable counts would overlap."
        )

    # Treat out-of-range coordinates and exact (0, 0) fixes as missing.
    invalid_coordinates = (
        ~frame["latitude"].between(-90, 90)
        | ~frame["longitude"].between(-180, 180)
        | (frame["latitude"].eq(0) & frame["longitude"].eq(0))
    ) & frame[["latitude", "longitude"]].notna().all(axis=1)
    frame.loc[invalid_coordinates, ["latitude", "longitude"]] = np.nan

    return frame, int(invalid_coordinates.sum())


def location_statistics(frame):
    """Per-hive location counts and haversine steps between successive fixes."""
    rounded = frame[["hive_id", "latitude", "longitude"]].dropna().copy()
    rounded[["latitude", "longitude"]] = rounded[["latitude", "longitude"]].round(LOCATION_DECIMALS)
    locations_per_hive = rounded.drop_duplicates().groupby("hive_id").size()

    locations = (
        frame[["hive_id", "ts_hour", "latitude", "longitude"]]
        .dropna()
        .sort_values(["hive_id", "ts_hour"])
        .copy()
    )
    previous = locations.groupby("hive_id")[["latitude", "longitude"]].shift()
    latitude = np.radians(locations["latitude"])
    previous_latitude = np.radians(previous["latitude"])
    longitude_change = np.radians(locations["longitude"] - previous["longitude"])
    haversine = (
        np.sin((latitude - previous_latitude) / 2) ** 2
        + np.cos(latitude) * np.cos(previous_latitude) * np.sin(longitude_change / 2) ** 2
    )
    locations["step_km"] = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(haversine.clip(0, 1)))

    changed_steps = locations.loc[locations["step_km"].gt(0), "step_km"]
    distances_by_hive = (
        locations.groupby("hive_id")
        .agg(
            recorded_location_changes=("step_km", lambda values: int(values.gt(0).sum())),
            largest_recorded_step_km=("step_km", "max"),
            sum_recorded_steps_km=("step_km", lambda values: values.sum(min_count=1)),
        )
        .reset_index()
    )
    return locations_per_hive, changed_steps, distances_by_hive


def hive_table(frame, distances_by_hive):
    """One row per hive: time span, rows, days, usable/rejected changes, weights, distances."""
    return (
        frame.groupby("hive_id")
        .agg(
            first_timestamp=("ts_hour", "min"),
            last_timestamp=("ts_hour", "max"),
            hourly_rows=("ts_hour", "size"),
            hive_days=("date", "nunique"),
            usable_changes=("delta_w", "count"),
            rejected_changes=("delta_outlier", "sum"),
            mean_weight_kg=("w_filled", "mean"),
            mean_hourly_change_kg=("delta_w", "mean"),
            sd_hourly_change_kg=("delta_w", "std"),
        )
        .reset_index()
        .merge(distances_by_hive, on="hive_id", how="left", validate="one_to_one")
    )


def summary_table(frame, by_hive, locations_per_hive, changed_steps, n_invalid_coordinates):
    """The post-cleaning summary (Table 4): one statistic per row."""
    hive_days = frame.groupby(["hive_id", "date"]).size()
    days_per_hive = frame[["hive_id", "date"]].drop_duplicates().groupby("hive_id").size()
    n_outliers = int(frame["delta_outlier"].sum())
    n_clean_deltas = int(frame["delta_w"].notna().sum())
    n_calculable_deltas = n_clean_deltas + n_outliers
    time_zone = frame["ts_hour"].dt.tz
    time_zone_label = str(time_zone) if time_zone is not None else "naive (not stated)"
    relocation_steps = changed_steps[changed_steps.gt(RELOCATION_THRESHOLD_KM)]

    return pd.DataFrame(
        [
            ("Retained hives", frame["hive_id"].nunique()),
            (
                f"Hives with more than one distinct location "
                f"(coordinates rounded to {LOCATION_DECIMALS} decimals)",
                int(locations_per_hive.gt(1).sum()),
            ),
            (
                f"Hives with a recorded location step exceeding {RELOCATION_THRESHOLD_KM:g} km",
                int(by_hive["largest_recorded_step_km"].gt(RELOCATION_THRESHOLD_KM).sum()),
            ),
            (
                f"Location steps exceeding {RELOCATION_THRESHOLD_KM:g} km",
                int(relocation_steps.size),
            ),
            (
                f"Mean of location steps exceeding {RELOCATION_THRESHOLD_KM:g} km (km)",
                relocation_steps.mean(),
            ),
            (
                f"Median of location steps exceeding {RELOCATION_THRESHOLD_KM:g} km (km)",
                relocation_steps.median(),
            ),
            (
                f"Mean largest step among hives with a step exceeding "
                f"{RELOCATION_THRESHOLD_KM:g} km (km)",
                by_hive.loc[
                    by_hive["largest_recorded_step_km"].gt(RELOCATION_THRESHOLD_KM),
                    "largest_recorded_step_km",
                ].mean(),
            ),
            ("Mean nonzero step between successive GPS fixes (km)", changed_steps.mean()),
            ("Median nonzero step between successive GPS fixes (km)", changed_steps.median()),
            ("Largest recorded location step (km)", changed_steps.max()),
            ("Rows with invalid coordinates set to missing", n_invalid_coordinates),
            ("Retained hive-days", len(hive_days)),
            ("Hourly panel rows", len(frame)),
            ("First timestamp", frame["ts_hour"].min()),
            ("Last timestamp", frame["ts_hour"].max()),
            ("Timestamp time zone", time_zone_label),
            ("Hive-days with 24 rows", int(hive_days.eq(24).sum())),
            ("Share of hive-days with 24 rows (percent)", 100 * hive_days.eq(24).mean()),
            ("Rows with filled hive weight", int(frame["w_filled"].notna().sum())),
            ("Rows with missing filled hive weight", int(frame["w_filled"].isna().sum())),
            ("Usable cleaned hourly changes", n_clean_deltas),
            ("Rejected hourly-change outliers", n_outliers),
            (
                "Rejected share of calculable changes (percent)",
                100 * n_outliers / n_calculable_deltas if n_calculable_deltas else float("nan"),
            ),
            ("Rows with missing cleaned hourly change", int(frame["delta_w"].isna().sum())),
            (
                "Rows with missing latitude or longitude",
                int(frame[["latitude", "longitude"]].isna().any(axis=1).sum()),
            ),
            ("Minimum retained days per hive", int(days_per_hive.min())),
            ("Median retained days per hive", float(days_per_hive.median())),
            ("Maximum retained days per hive", int(days_per_hive.max())),
        ],
        columns=["statistic", "value"],
    )


def descriptive_table(frame, by_hive):
    """Descriptives of weight and weight change (Table 5), pooled and per hive."""
    return pd.DataFrame(
        [
            describe("Filled hive weight (kg), pooled hourly rows", frame["w_filled"]),
            describe("Cleaned hourly weight change (kg), pooled hourly rows", frame["delta_w"]),
            describe("Mean hive weight per hive (kg)", by_hive["mean_weight_kg"]),
            describe("Mean hourly weight change per hive (kg)", by_hive["mean_hourly_change_kg"]),
            describe("SD of hourly weight change per hive (kg)", by_hive["sd_hourly_change_kg"]),
        ]
    )


def print_appendix_a1_diagnostic(frame):
    """Print (do not save) the hive-day check quoted in Appendix A.1.

    The 20 hive-days with the largest net gain, as the sum of cleaned hourly
    changes (flagged changes are missing), and their largest hourly gain.
    """
    by_day = frame.groupby(["hive_id", "date"])["delta_w"]
    top_days = by_day.sum().nlargest(20)
    top_hourly_gain = by_day.max().loc[top_days.index].max()
    print(
        f"\n[A.1] 20 hive-days with the largest net gain: {top_days.min():.2f} to "
        f"{top_days.max():.2f} kg per day; largest hourly gain on these days {top_hourly_gain:.2f} kg"
    )


def main():
    """Compute, save and print the post-cleaning statistics."""
    frame, n_invalid_coordinates = load_and_validate()
    locations_per_hive, changed_steps, distances_by_hive = location_statistics(frame)
    by_hive = hive_table(frame, distances_by_hive)
    summary = summary_table(frame, by_hive, locations_per_hive, changed_steps, n_invalid_coordinates)
    descriptive = descriptive_table(frame, by_hive)
    summary_latex = summary.assign(value=summary["value"].map(format_value))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_table(summary, "table_04_hive_post_cleaning_summary", latex_table=summary_latex)
    save_table(descriptive, "table_05_hive_post_cleaning_descriptives", latex_table=descriptive)
    save_table(by_hive, "hive_post_cleaning_statistics_by_hive")

    print("=" * 80)
    print("POST-CLEANING HIVE STATISTICS")
    print("=" * 80)
    print(summary_latex.to_string(index=False))
    print(
        "\nLocation distances connect successive valid coordinates; "
        "they may include GPS noise and are not actual travel distances."
    )
    print("\nCleaned-variable descriptives:")
    print(descriptive.to_string(index=False))
    print_appendix_a1_diagnostic(frame)
    print(f"\nSaved outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
