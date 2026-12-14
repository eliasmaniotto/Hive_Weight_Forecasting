"""Summarise the hourly weather variables after interpolation to hives."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "02_Weather_data_ERA5" / "ERA5_interpolated_to_hive_locations.csv"
OUTPUT = ROOT / "05_Preliminary_Statistics" / "outputs"
START = pd.Timestamp("2022-04-01")
END = pd.Timestamp("2022-08-31")


raw = pd.read_csv(
    INPUT,
    usecols=[
        "hive_id",
        "ts_hour",
        "temperature2meter_ERA",
        "dewpoint2meter_ERA",
        "surfacepressure_ERA",
        "totalprecipitation_ERA",
        "surfacesolarradiationdownwards_ERA",
    ],
    low_memory=False,
)
raw["ts_hour"] = pd.to_datetime(raw["ts_hour"], errors="coerce")
raw = raw[(raw["ts_hour"] >= START) & (raw["ts_hour"] < END + pd.Timedelta(days=1))]

weather = pd.DataFrame({
    "Air temperature": pd.to_numeric(raw["temperature2meter_ERA"]) - 273.15,
    "Dew-point temperature": pd.to_numeric(raw["dewpoint2meter_ERA"]) - 273.15,
    "Surface pressure": pd.to_numeric(raw["surfacepressure_ERA"]) / 100,
    "Hourly precipitation": pd.to_numeric(raw["totalprecipitation_ERA"]) * 1000,
    "Solar radiation": pd.to_numeric(raw["surfacesolarradiationdownwards_ERA"]) / 3600,
})

units = [r"$^\circ$C", r"$^\circ$C", "hPa", "mm", r"W\,m$^{-2}$"]
summary = pd.DataFrame({
    "Variable": weather.columns,
    "Unit": units,
    "N": weather.count().to_numpy(),
    "Mean": weather.mean().to_numpy(),
    "SD": weather.std().to_numpy(),
    "Min": weather.min().to_numpy(),
    "P25": weather.quantile(0.25).to_numpy(),
    "Median": weather.median().to_numpy(),
    "P75": weather.quantile(0.75).to_numpy(),
    "Max": weather.max().to_numpy(),
})

if summary["N"].nunique() != 1:
    raise RuntimeError("The retained weather variables have different sample sizes.")

n = int(summary["N"].iloc[0])
n_latex = f"{n:,}".replace(",", r"{,}")
decimals = [2, 2, 2, 3, 2]
rows = []
for row, digits in zip(summary.itertuples(index=False), decimals):
    values = [row.Mean, row.SD, row.Min, row.P25, row.Median, row.P75, row.Max]
    mean, sd, minimum, p25, median, p75, maximum = [
        f"{value:.{digits}f}" for value in values
    ]
    rows.append(
        f"{row.Variable} & {row.Unit} & {mean} & {sd} & {minimum} & "
        f"{p25} & {median} & {p75} & {maximum} \\\\"
    )

latex = "\n".join([
    r"\begin{table}[H]",
    r"\centering",
    r"\scriptsize",
    r"\renewcommand{\arraystretch}{1.12}",
    r"\setlength{\tabcolsep}{3pt}",
    r"\begin{tabular}{@{}llrrrrrrr@{}}",
    r"\toprule",
    r"\textbf{Variable} & \textbf{Unit} & \textbf{Mean} & \textbf{SD} & "
    r"\textbf{Min} & \textbf{P25} & \textbf{Median} & \textbf{P75} & "
    r"\textbf{Max} \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
    r"\label{tab:interpolated_weather_statistics}",
    r"\end{table}",
])

OUTPUT.mkdir(parents=True, exist_ok=True)
summary.to_csv(OUTPUT / "interpolated_weather_statistics.csv", index=False)
(OUTPUT / "interpolated_weather_statistics.tex").write_text(latex + "\n", encoding="utf-8")

print(latex)
print(f"\nSaved outputs in: {OUTPUT}")

# --- Diagnostic: solar threshold of the weather indicator (prints only) ---
# Sunny days: the tenth of hive-days in June and July with the highest daily
# total radiation. For each origin hour, compare their mean four-hour sum before
# the origin with the 2200 W h m-2 threshold of the solar indicator.
SOLAR_THRESHOLD = 2200
solar = pd.DataFrame({
    "hive_id": raw["hive_id"],
    "ts_hour": raw["ts_hour"],
    "S": weather["Solar radiation"],
})
solar = solar[solar["ts_hour"].dt.month.isin([6, 7])]
solar["date"] = solar["ts_hour"].dt.normalize()
solar["hour"] = solar["ts_hour"].dt.hour
daily = solar.groupby(["hive_id", "date"])["S"].sum() / 1000          # kWh m-2 per day
sunny = daily[daily >= daily.quantile(0.9)].index
profile = (solar.set_index(["hive_id", "date"]).loc[sunny]
           .groupby("hour")["S"].mean())                               # W m-2, hour ending at UTC
print("\n[Solar] Sunny days: top 10% of hive-days in June-July by daily radiation")
print(f"[Solar] Daily total: sunny days {daily.loc[sunny].mean():.2f} kWh m-2, "
      f"median of all days {daily.median():.2f} | midday peak {profile.max():.0f} W m-2 "
      f"at {profile.idxmax():02d}:00 UTC | 24-hour mean {profile.sum() / 24:.0f} W m-2")
print(f"[Solar] Four-hour sum before each origin on sunny days vs {SOLAR_THRESHOLD} W h m-2:")
for origin in range(9, 16):
    four_hours = profile.loc[origin - 3:origin].sum()
    print(f"    {origin:02d}:00 UTC: {four_hours:,.0f} W h m-2 "
          f"({'above' if four_hours >= SOLAR_THRESHOLD else 'below'} the threshold)")
