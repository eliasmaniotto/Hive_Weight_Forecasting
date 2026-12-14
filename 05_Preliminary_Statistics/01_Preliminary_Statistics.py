"""Create the manuscript's monthly full-day hive-change table."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "01_Preliminaries" / "hourly_dataframe_new.csv"
OUTPUT_DIR = ROOT / "05_Preliminary_Statistics" / "outputs"
START = pd.Timestamp("2022-04-01")
# Exclusive upper bound: this includes every hour through 31 August.
END_EXCLUSIVE = pd.Timestamp("2022-09-01")
MONTHS = ["April", "May", "June", "July", "August"]


def main():
    frame = pd.read_csv(INPUT_FILE, usecols=["ts_hour", "delta_w"])
    frame["ts_hour"] = pd.to_datetime(frame["ts_hour"], errors="coerce")
    frame["delta_w"] = pd.to_numeric(frame["delta_w"], errors="coerce")
    frame = frame[
        frame["ts_hour"].between(START, END_EXCLUSIVE, inclusive="left")
        & frame["delta_w"].notna()
    ].copy()
    frame["month"] = pd.Categorical(
        frame["ts_hour"].dt.month_name(), categories=MONTHS, ordered=True
    )

    table = (
        frame.groupby("month", observed=True)["delta_w"]
        .agg(
            observations="count",
            mean="mean",
            sd="std",
            p25=lambda values: values.quantile(0.25),
            median="median",
            p75=lambda values: values.quantile(0.75),
            mean_absolute_change=lambda values: values.abs().mean(),
        )
        .reset_index()
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_DIR / "monthly_hourly_delta_statistics"
    table.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".tex").write_text(
        table.to_latex(index=False, float_format="%.4f"), encoding="utf-8"
    )
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved table in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
