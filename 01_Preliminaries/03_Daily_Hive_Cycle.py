"""
03_Daily_Hive_Cycle.py

Daily cycle of hive weight by hour of the day. Reads hourly_dataframe_new.csv, writes nothing.
Hours in the data are UTC; we report them in Italian summer time (UTC + 2), which covers
the whole sample (April-August). Run from this folder:  python 03_Daily_Hive_Cycle.py

It prints four analyses:
  1. mean hourly weight change by local hour and month;
  2. how often a hive-day loses weight in the morning, gains during the day and loses at night;
  3. the local hour of the morning minimum and of the evening maximum weight;
  4. the size of the daily cycle compared with the net change of the day.
"""
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# Read the hourly panel and add local time
# ------------------------------------------------------------
UTC_TO_LOCAL_HOURS = 2  # Italian summer time

panel = pd.read_csv(Path(__file__).parent / "hourly_dataframe_new.csv", parse_dates=["ts_hour"])
panel["date"] = panel["ts_hour"].dt.normalize()
panel["month"] = panel["ts_hour"].dt.month
# Local hour runs from 2 to 25: 23:00 UTC becomes 25, i.e. 01:00 of the next day.
panel["local_hour"] = panel["hour"] + UTC_TO_LOCAL_HOURS
panel["flag"] = panel["delta_outlier"].astype(bool)


# ------------------------------------------------------------
# 1. Mean hourly change (g) by local hour and month, without the flagged changes
# ------------------------------------------------------------
changes = panel[~panel["flag"] & panel["delta_w"].notna()].copy()
changes["clock"] = changes["local_hour"] % 24  # 0-23 on the local clock

mean_change_g = changes.pivot_table(index="clock", columns="month", values="delta_w") * 1000
print("1. Mean hourly change (g), by local hour (end of hour) and month")
print(mean_change_g.round(0), "\n")


# ------------------------------------------------------------
# 2. Morning (05-09), day (10-21) and night (22-04) change of each hive-day
# ------------------------------------------------------------
changes["part"] = np.select(
    [changes["clock"].between(5, 9), changes["clock"].between(10, 21)],
    ["morning", "day"],
    "night",
)
# One row per hive-day, one column per part of the day; days missing a part are dropped.
change_by_part = changes.groupby(["hive_id", "date", "part"])["delta_w"].sum().unstack().dropna()
part_month = change_by_part.index.get_level_values("date").month.rename("month")
expected_signs = pd.DataFrame({
    "morning_loss": change_by_part["morning"] < 0,
    "day_gain": change_by_part["day"] > 0,
    "night_loss": change_by_part["night"] < 0,
})

print("2. Share of hive-days with morning loss, day gain, night loss, and median change (kg)")
sign_shares = expected_signs.groupby(part_month).mean().round(2)
print(sign_shares.assign(hive_days=expected_signs.groupby(part_month).size()))
print(change_by_part[["morning", "day", "night"]].groupby(part_month).median().round(3), "\n")


# ------------------------------------------------------------
# Complete hive-days: 24 weights and no flagged change.
# daily_weights has one row per hive-day and one column per local hour (2-25).
# ------------------------------------------------------------
day_counts = panel.groupby(["hive_id", "date"]).agg(n=("w_filled", "count"), bad=("flag", "any"))
complete_days = day_counts.index[(day_counts["n"] == 24) & ~day_counts["bad"]]
daily_weights = panel.pivot_table(
    index=["hive_id", "date"], columns="local_hour", values="w_filled"
).loc[complete_days]
day_month = daily_weights.index.get_level_values("date").month.rename("month")
print(f"Complete hive-days: {len(daily_weights):,}\n")


# ------------------------------------------------------------
# 3. Hour of the lowest weight in the morning (04-14) and of the highest in the evening (14-01)
# ------------------------------------------------------------
extreme_hours = pd.DataFrame({
    "morning_min": daily_weights.loc[:, 4:14].idxmin(axis=1),
    "evening_max": daily_weights.loc[:, 14:25].idxmax(axis=1),
})
print("3. Local hour of the morning minimum and evening maximum: quartiles (25 = 01:00)")
print(extreme_hours.groupby(day_month).quantile([0.25, 0.5, 0.75]).unstack(), "\n")


# ------------------------------------------------------------
# 4. Size of the daily cycle (max - min after removing the day's linear trend) vs net change
# ------------------------------------------------------------
hour_index = np.arange(24)
weights = daily_weights.to_numpy()
# Fit one straight line per hive-day and keep what is left: the daily cycle.
slope, intercept = np.polyfit(hour_index, weights.T, 1)
cycle = weights - (np.outer(slope, hour_index) + intercept[:, None])
amplitude = pd.Series(cycle.max(axis=1) - cycle.min(axis=1), index=daily_weights.index)

net_change = daily_weights[25] - daily_weights[2]  # 23:00 UTC minus 00:00 UTC
net_class = pd.cut(net_change, [-99, -0.3, 0, 0.3, 1, 99],
                   labels=["< -0.3", "-0.3 to 0", "0 to 0.3", "0.3 to 1", "> 1 kg"])

print("4. Median amplitude (kg) by net daily change, and by month")
print(amplitude.groupby(net_class, observed=True).agg(["size", "median"]).round(3))
print(amplitude.groupby(day_month).median().round(3).to_dict())
print(f"Correlation(amplitude, net change) = {amplitude.corr(net_change):.2f}")
