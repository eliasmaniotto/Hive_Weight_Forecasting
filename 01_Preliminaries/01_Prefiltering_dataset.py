"""Clean the raw 3Bee scale readings into the hourly hive panel (stage 01, first script).

Reads
    00_Data/2022_MAR-OCT.csv: one row per scale reading, with hive_id, acquired_at,
    weight ("value w") and coordinates ("value lat", "value long").

Cleaning rules, in order
    1. Keep readings from 1 April to 31 August 2022, drop two excluded hives, and keep
       hives with at least one coordinate inside Italy.
    2. Drop readings of 20 kg or less (MIN_WEIGHT): empty scale or measurement error.
    3. Average the readings of each hive and hour into one hourly weight.
    4. Keep a hive-day only if it has at least 22 of its 24 hourly weights
       (MIN_HOURS_PER_DAY), and keep only runs of at least 30 consecutive such days
       (MIN_CONSECUTIVE_DAYS).
    5. Fill a missing hour only with the most recent earlier weight of the same hive
       on the same day, so no later value enters the record.
    6. Compute the hourly weight change delta_w and set changes outside +/-1.5 kg
       (DELTA_MIN, DELTA_MAX) to missing, flagged in delta_outlier.
    7. Attach the first valid coordinate of each day, available only from the hour it
       was recorded; earlier hours use the latest past coordinate.

Writes
    01_Preliminaries/hourly_dataframe_new.csv: one row per hive and hour, with
    w_filled, delta_w, delta_outlier, latitude and longitude.

The [Raw], [Weight], [Hours], [Runs] and [Delta] lines it prints are the diagnostics
quoted in Appendix A.1 of the paper.
Run from this folder:  python 01_Prefiltering_dataset.py
"""


from pathlib import Path
import pandas as pd

# #  -----------------------------
# #  Settings
# #  -----------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR  = ROOT / "00_Data"
OUT_DIR   = ROOT / "01_Preliminaries"

RAW_CSV = DATA_DIR / "2022_MAR-OCT.csv"
OUT_CSV = OUT_DIR / "hourly_dataframe_new.csv"

START_DATE  = "2022-04-01 00:00:00"
END_DATE    = "2022-08-31 23:59:59"

MIN_WEIGHT              =   20.0
MIN_HOURS_PER_DAY       =   22.0
MIN_CONSECUTIVE_DAYS    =   30
DELTA_MIN               =   -1.5
DELTA_MAX               =   1.5

IT_LAT_MIN, IT_LAT_MAX  =  35.0, 47.6
IT_LON_MIN, IT_LON_MAX  =  6.0, 19.8
EXCLUDE_HIVE_IDS        =  {"10187", "6748"}

# -------------------------
# Read raw observations
# -------------------------

df = pd.read_csv(RAW_CSV)

df["hive_id"]      =  df["hive_id"].astype("string").str.strip()
df["acquired_at"]  =  pd.to_datetime(df["acquired_at"], errors="coerce")
df["value w"]      =  pd.to_numeric(df["value w"], errors="coerce")
df["value lat"]    =  pd.to_numeric(df["value lat"], errors="coerce")
df["value long"]   =  pd.to_numeric(df["value long"], errors="coerce")

df = df.dropna(subset=["hive_id", "acquired_at", "value w"])


# -----------------------------
# Keep the study period and construct past-only daily hive locations
# -----------------------------

df = df[df["acquired_at"].between(START_DATE, END_DATE)]
df = df[~df["hive_id"].isin(EXCLUDE_HIVE_IDS)].copy()

# Use the first valid coordinate recorded each day. A full-day median would
# use observations recorded after the forecast origin and create look-ahead.
valid_location = (
    df["value lat"].between(IT_LAT_MIN, IT_LAT_MAX)
    & df["value long"].between(IT_LON_MIN, IT_LON_MAX)
)
location_rows = df.loc[
    valid_location,
    ["hive_id", "acquired_at", "value lat", "value long"],
].copy()
location_rows["date"] = location_rows["acquired_at"].dt.normalize()
location_rows["location_hour"] = location_rows["acquired_at"].dt.floor("h")
daily_locations = (
    location_rows.sort_values(["hive_id", "date", "acquired_at"])
    .drop_duplicates(["hive_id", "date"], keep="first")
    .rename(columns={"value lat": "latitude", "value long": "longitude"})
    [["hive_id", "date", "location_hour", "latitude", "longitude"]]
)

eligible_hives = daily_locations["hive_id"].drop_duplicates()
df = df[df["hive_id"].isin(eligible_hives)]


# Number of hives before cleaning
n_hive_hours_raw = len(df.assign(h=df["acquired_at"].dt.floor("h"))[["hive_id", "h"]].drop_duplicates())
print(f"\n[Raw] Before cleaning: {df['hive_id'].nunique()} hives | "
      f"{len(df):,} readings | {n_hive_hours_raw:,} hourly records")

# --- Diagnostic: readings at or below the minimum weight ---
# Readings exactly equal to MIN_WEIGHT are removed by the filter below, so
# they are counted here as well.
below = df.loc[df["value w"].le(MIN_WEIGHT), "value w"]
print(f"\n[Weight] Readings at or below {MIN_WEIGHT:g} kg: {len(below):,} "
      f"of {len(df):,} ({100 * len(below) / len(df):.2f}%)")
print(f"[Weight] Distribution of these readings (kg):\n{below.describe().round(2).to_string()}")
weight_bins = [-float("inf"), 0, 5, 10, 15, MIN_WEIGHT]
print("[Weight] Readings at or below the threshold by range (% of them):")
print((pd.cut(below, weight_bins).value_counts(normalize=True, sort=False) * 100)
      .round(1).to_string())
hive_median = df.groupby("hive_id")["value w"].median()
print(f"[Weight] Hives with median weight at or below {MIN_WEIGHT:g} kg: "
      f"{(hive_median <= MIN_WEIGHT).sum()} of {hive_median.size}")
above = df.loc[df["value w"].gt(MIN_WEIGHT), "value w"]
print(f"[Weight] Share at or below 5 kg among readings at or below {MIN_WEIGHT:g} kg: "
      f"{100 * below.le(5).mean():.1f}%")
print(f"[Weight] Readings above {MIN_WEIGHT:g} kg: {len(above):,} | median {above.median():.1f} kg | "
      f"IQR {above.quantile(0.25):.1f}-{above.quantile(0.75):.1f} kg")

# Keep the readings needed for the robustness check of the weight threshold.
weight_check = df[["hive_id", "acquired_at", "value w"]].copy()

df = df[df["value w"] > MIN_WEIGHT]


# -----------------------------
# Collapse repeated readings to one hive-hour
# -----------------------------

df["ts_hour"] = df["acquired_at"].dt.floor("h")

hourly = (
    df.groupby(["hive_id", "ts_hour"], as_index=False)
    .agg(w=("value w", "mean"))
)

hourly["date"] = hourly["ts_hour"].dt.normalize()
hourly["hour"] = hourly["ts_hour"].dt.hour


# -----------------------------
# Keep hive-days in at least one 30-day continuous run
# -----------------------------

good_days = (
    hourly.groupby(["hive_id", "date"], as_index=False)
    .agg(n_hours=("hour", "nunique"))
)


# --- Diagnostic: observed hours per hive-day ---
def final_days(all_days, min_hours, min_run):
    """Hive-days and hives kept for a pair of thresholds (diagnostic only)."""
    kept = all_days[all_days["n_hours"] >= min_hours].sort_values(["hive_id", "date"]).copy()
    gap = kept.groupby("hive_id")["date"].diff().ne(pd.Timedelta(days=1))
    kept["run"] = gap.groupby(kept["hive_id"]).cumsum()
    run_len = kept.groupby(["hive_id", "run"])["date"].transform("size")
    kept = kept[run_len >= min_run]
    return len(kept), kept["hive_id"].nunique()


n_hours = good_days["n_hours"]
complete = n_hours >= MIN_HOURS_PER_DAY
print(f"\n[Hours] Hive-days with any reading: {len(good_days):,}")
print("[Hours] Observed hours per hive-day (% of hive-days):")
print((pd.cut(n_hours, [0, 9, 13, 21, 24]).value_counts(normalize=True, sort=False) * 100)
      .round(1).to_string())
print(f"[Hours] Hive-days with at least {MIN_HOURS_PER_DAY:g} hours: "
      f"{complete.sum():,} ({100 * complete.mean():.1f}%)")
# The distribution is bimodal: two-hourly scales give at most 12 to 13 hours a
# day, hourly scales give 22 to 24. The threshold lies in the gap between them.
print(f"[Hours] Bimodality: at most 12 hours {100 * (n_hours <= 12).mean():.1f}% | "
      f"14 to {MIN_HOURS_PER_DAY - 1:g} hours {100 * n_hours.between(14, MIN_HOURS_PER_DAY - 1).mean():.1f}% | "
      f"{MIN_HOURS_PER_DAY:g} to 24 hours {100 * complete.mean():.1f}%")
print("[Hours] Complete hive-days for other thresholds, relative to "
      f"{MIN_HOURS_PER_DAY:g} hours (before the run rule):")
for m in [15, 20, 23, 24]:
    print(f"    {m} hours: {(n_hours >= m).sum():,} hive-days "
          f"({100 * ((n_hours >= m).sum() / complete.sum() - 1):+.1f}%)")
print(f"[Hours] Robustness to the minimum number of hours "
      f"(with the {MIN_CONSECUTIVE_DAYS}-day rule):")
for m in [20, 21, 22, 23, 24]:
    n_days, n_hives = final_days(good_days, m, MIN_CONSECUTIVE_DAYS)
    print(f"    {m} hours: {n_days:,} hive-days, {n_hives} hives")

# --- Diagnostic: robustness to the weight threshold ---
# Recomputes hours per day with readings above 15 and 25 kg, then applies the
# same hour and run rules.
print("[Weight] Robustness to the weight threshold (final sample):")
for w_min in [15.0, MIN_WEIGHT, 25.0]:
    check = weight_check[weight_check["value w"] > w_min].copy()
    check["ts_hour"] = check["acquired_at"].dt.floor("h")
    check["date"] = check["ts_hour"].dt.normalize()
    check_days = (
        check.groupby(["hive_id", "date"], as_index=False)
        .agg(n_hours=("ts_hour", "nunique"))
    )
    n_days, n_hives = final_days(check_days, MIN_HOURS_PER_DAY, MIN_CONSECUTIVE_DAYS)
    print(f"    {w_min:g} kg: {n_days:,} hive-days, {n_hives} hives")
del weight_check

good_days = good_days[good_days["n_hours"] >= MIN_HOURS_PER_DAY].copy()
good_days = good_days.sort_values(["hive_id", "date"])

day_gap = good_days.groupby("hive_id")["date"].diff().ne(pd.Timedelta(days=1))
good_days["run_id"] = day_gap.groupby(good_days["hive_id"]).cumsum()

# --- Diagnostic: length of runs of complete days ---
run_length = good_days.groupby(["hive_id", "run_id"]).size()
print(f"\n[Runs] Runs of complete days: {len(run_length)} "
      f"(median length {run_length.median():.0f} days, max {run_length.max()})")
print(f"[Runs] Complete days in runs of at least {MIN_CONSECUTIVE_DAYS} days: "
      f"{100 * run_length[run_length >= MIN_CONSECUTIVE_DAYS].sum() / run_length.sum():.1f}%")
short_runs = run_length < MIN_CONSECUTIVE_DAYS
print(f"[Runs] Runs shorter than {MIN_CONSECUTIVE_DAYS} days: {short_runs.sum()} of {len(run_length)} "
      f"({100 * short_runs.mean():.1f}% of runs), holding "
      f"{100 * run_length[short_runs].sum() / run_length.sum():.1f}% of complete days")
print("[Runs] Robustness to the minimum run length:")
for r in [7, 15, 30, 45]:
    n_days, n_hives = final_days(good_days, MIN_HOURS_PER_DAY, r)
    print(f"    {r} days: {n_days:,} hive-days, {n_hives} hives")

good_days = (
    good_days.groupby(["hive_id", "run_id"], group_keys=False)
    .filter(lambda x: len(x) >= MIN_CONSECUTIVE_DAYS)
)

hourly = hourly.merge(good_days[["hive_id", "date"]], on=["hive_id", "date"], how="inner")

# -----------------------------
# Build a full 24-hour grid and fill missing within-day weights
# -----------------------------

hive_days = hourly[["hive_id", "date"]].drop_duplicates()
hours = pd.DataFrame({"hour": range(24)})

grid = hive_days.merge(hours, how="cross")
grid["ts_hour"] = grid["date"] + pd.to_timedelta(grid["hour"], unit="h")

grid = grid.merge(hourly[["hive_id", "ts_hour", "w"]], on=["hive_id", "ts_hour"], how="left")
grid = grid.sort_values(["hive_id", "ts_hour"]).reset_index(drop=True)

# Fill only inside the same hive-day.
grid["w_filled"] = grid.groupby(["hive_id", "date"])["w"].ffill()

# #  -----------------------------
# #  Hourly weight change
# #  -----------------------------

g = grid.groupby("hive_id", sort=False)
continuous_hour = grid["ts_hour"].sub(g["ts_hour"].shift()).eq(pd.Timedelta(hours=1))

grid["delta_w"] = g["w_filled"].diff().where(continuous_hour)
delta_available = grid["delta_w"].notna()
delta_in_range = grid["delta_w"].between(DELTA_MIN, DELTA_MAX)
grid["delta_outlier"] = delta_available & ~delta_in_range
n_available_deltas = int(delta_available.sum())
n_delta_outliers = int(grid["delta_outlier"].sum())
n_below_delta_min = int(grid["delta_w"].lt(DELTA_MIN).sum())
n_above_delta_max = int(grid["delta_w"].gt(DELTA_MAX).sum())

# --- Diagnostic: retained changes and removed jumps ---
# delta_w still contains the changes before removal at this point.
raw_delta = grid["delta_w"].dropna()
kept_delta = raw_delta[raw_delta.between(DELTA_MIN, DELTA_MAX)]
removed = grid.loc[grid["delta_outlier"], "delta_w"]

print(f"\n[Delta] 99% of all hourly changes lie within "
      f"+/-{raw_delta.abs().quantile(0.99):.2f} kg")
print("[Delta] Retained |change| quantiles (kg):")
print(kept_delta.abs().quantile([0.5, 0.9, 0.99, 0.999]).round(3).to_string())
print("[Delta] Removed |change| (kg):")
print(removed.abs().describe(percentiles=[0.25, 0.5, 0.75]).round(2).to_string())

# Spikes reversing within the next hour vs persistent steps
next_delta = g["delta_w"].shift(-1)[grid["delta_outlier"]]
spike = (next_delta * removed < 0) & (next_delta.abs() > 0.5 * removed.abs())
print(f"[Delta] Spikes reversing within one hour: {spike.sum()} ({100 * spike.mean():.0f}%) | "
      f"persistent steps: {(~spike).sum()} ({100 * (~spike).mean():.0f}%)")
# Changes followed in the next hour by an opposite change larger than DELTA_MAX (Appendix A.1)
reverse_large = (next_delta * removed < 0) & (next_delta.abs() > DELTA_MAX)
print(f"[Delta] Followed by an opposite change above {DELTA_MAX:g} kg in the next hour: "
      f"{reverse_large.sum()}")

# Time of day (hours in the data clock; add 2 for Italian summer time)
removed_hour = grid.loc[grid["delta_outlier"], "hour"]
print(f"[Delta] Removed changes between 20:00 and 06:59 (data clock): "
      f"{100 * (~removed_hour.between(7, 19)).mean():.0f}%")

# Sensitivity to the threshold
print("[Delta] Changes exceeding each threshold:")
for t in [1.0, 1.5, 2.0, 3.0]:
    n = int((raw_delta.abs() > t).sum())
    print(f"    {t:.1f} kg: {n:,} ({100 * n / len(raw_delta):.2f}%)")

# Invalid changes remain missing. Filling a rejected change would turn an
# outlier into an artificial observed movement in targets and regressors.
grid.loc[grid["delta_outlier"], "delta_w"] = pd.NA
grid = grid.drop(columns=["w"])

# -----------------------------
# Add the first observed daily location
# -----------------------------

retained_hives = grid["hive_id"].drop_duplicates()
daily_locations = daily_locations[
    daily_locations["hive_id"].isin(retained_hives)
].copy()

daily_locations = daily_locations.sort_values(["hive_id", "date"]).reset_index(drop=True)

out = grid.merge(
    daily_locations[
        ["hive_id", "date", "location_hour", "latitude", "longitude"]
    ],
    on=["hive_id", "date"],
    how="left",
    validate="many_to_one",
)
# The daily coordinate becomes available only from its observation hour.
# Earlier hours, or days without coordinates, use the latest past location.
location_is_available = out["location_hour"].le(out["ts_hour"])
out.loc[~location_is_available, ["latitude", "longitude"]] = pd.NA
out[["latitude", "longitude"]] = (
    out.groupby("hive_id", sort=False)[["latitude", "longitude"]].ffill()
)
unresolved_locations = int(out[["latitude", "longitude"]].isna().any(axis=1).sum())
if unresolved_locations:
    raise RuntimeError(
        f"{unresolved_locations:,} hourly rows have no current or past hive location."
    )

out = out[
    [
        "hive_id",
        "date",
        "ts_hour",
        "hour",
        "w_filled",
        "delta_w",
        "delta_outlier",
        "latitude",
        "longitude",
    ]
]


if out.duplicated(subset=["hive_id", "ts_hour"]).any():
    raise RuntimeError("Duplicate hive_id + ts_hour combinations found.")


OUT_DIR.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT_CSV, index=False)

print(f"\nSaved {OUT_CSV}")
print(f"Rows: {len(out):,} | hives: {out['hive_id'].nunique()}")
print(f"Date range: {out['ts_hour'].min()} -> {out['ts_hour'].max()}")
print(
    f"Rejected delta_w outliers: {n_delta_outliers:,}/{n_available_deltas:,} "
    f"({100 * n_delta_outliers / n_available_deltas:.3f}%)"
)
print(
    f"Hourly weight changes below {DELTA_MIN:g} kg: {n_below_delta_min:,} | "
    f"above +{DELTA_MAX:g} kg: {n_above_delta_max:,}"
)
