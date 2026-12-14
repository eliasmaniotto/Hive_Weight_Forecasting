"""
07_Seasonal_Profile_Figure.py

Seasonal profile of hive weight change and of the five ERA5 weather variables, averaged
across hives, from 1 April to 31 August 2022. Replaces Appendix Tables A.1-A.3.
Makes six separate figures, one per variable, in the style of the other paper figures
(Computer Modern, navy and pale blue, embedded fonts).

Every PDF is saved at the exact size it prints at, for a text width of 483 pt, so LaTeX
includes it with no width option and never rescales the fonts:
  weight_change                        483 pt wide (full text width), stands alone;
  temperature, rainfall                0.49 x text width, top row of the weather figure;
  dew_point, pressure, solar_radiation 0.32 x text width, bottom row of the weather figure;
  all five weather figures have the same height (120 pt), so both rows line up.
The weight-change figure shows the mean across hives with bands for the 25th-75th and
5th-95th percentiles across hives of the daily mean hourly weight change.

Reads  ../01_Preliminaries/hourly_dataframe_new.csv
       ../02_Weather_data_ERA5/ERA5_interpolated_to_hive_locations.csv
Writes seasonal_<name>.pdf and .png in figures_statistics_hives_and_weather/.
Run from this folder:  python 07_Seasonal_Profile_Figure.py
"""
import sys
from pathlib import Path

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "figures_statistics_hives_and_weather"
OUT.mkdir(parents=True, exist_ok=True)

TEXT_WIDTH = 483                      # TeX points; matplotlib inches = points / 72.27
WEATHER_HEIGHT = 120                  # same height for the top and bottom rows of the weather figure
LARGE = (0.49 * TEXT_WIDTH, WEATHER_HEIGHT)   # width, height in TeX points
SMALL = (0.32 * TEXT_WIDTH, WEATHER_HEIGHT)
NAVY, MID_BLUE, PALE_BLUE = "#1F4E79", "#A9C1D9", "#DCE6EF"   # colours of the paper figures
SEASON = (pd.Timestamp("2022-04-01"), pd.Timestamp("2022-08-31"))   # last plotted day: 31 Aug
PAPER_STYLE = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
               "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
               "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None,
               "axes.spines.top": False, "axes.spines.right": False}

# Hive weight changes (flagged changes are already missing in delta_w)
hives = pd.read_csv(ROOT / "01_Preliminaries" / "hourly_dataframe_new.csv",
                    usecols=["hive_id", "ts_hour", "delta_w"], parse_dates=["ts_hour"])

# ERA5 at the hive locations, converted to the units of the paper
era = pd.read_csv(ROOT / "02_Weather_data_ERA5" / "ERA5_interpolated_to_hive_locations.csv",
                  parse_dates=["ts_hour"])
era["T"] = era["temperature2meter_ERA"] - 273.15                    # K -> deg C
era["D"] = era["dewpoint2meter_ERA"] - 273.15                       # K -> deg C
era["P"] = era["surfacepressure_ERA"] / 100                         # Pa -> hPa
era["R"] = era["totalprecipitation_ERA"] * 1000                     # m -> mm
era["S"] = era["surfacesolarradiationdownwards_ERA"] / 3600         # J/m2 -> W/m2

df = hives.merge(era[["hive_id", "ts_hour", "T", "D", "P", "R", "S"]], on=["hive_id", "ts_hour"])
df["date"] = df["ts_hour"].dt.normalize()

# Daily value for each hive (rain is a daily total), then the mean across hives
per_hive = df.groupby(["hive_id", "date"]).agg(dw=("delta_w", "mean"), T=("T", "mean"),
                                               D=("D", "mean"), P=("P", "mean"),
                                               R=("R", "sum"), S=("S", "mean"))
daily = per_hive.groupby("date").mean()

# --- Diagnostic: first day the mean daily temperature reaches 18 deg C (prints only) ---
# 18 deg C is the lower bound of the temperature indicator; Appendix A.2 cites this date.
TEMP_MIN = 18.0
first_warm = daily["T"].ge(TEMP_MIN).idxmax()            # first True
summer = daily.loc["2022-06-01":"2022-08-31", "T"]
print(f"[Temperature] First day with mean daily temperature >= {TEMP_MIN:g} C: "
      f"{first_warm:%d %b} ({daily.loc[first_warm, 'T']:.2f} C)")
print(f"[Temperature] June-August: minimum {summer.min():.2f} C on {summer.idxmin():%d %b}, "
      f"{summer.lt(TEMP_MIN).sum()} days below {TEMP_MIN:g} C")

# Spread across hives of the daily mean weight change: 5th, 25th, 75th, 95th percentiles
bands = per_hive["dw"].dropna().groupby("date").quantile([0.05, 0.25, 0.75, 0.95]).unstack()


def new_axes(width_pt, height_pt):
    fig, ax = plt.subplots(figsize=(width_pt / 72.27, height_pt / 72.27))
    ax.grid(axis="y", color="#E5E5E5", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(*SEASON)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    return fig, ax


def save(fig, name):
    # No tight bounding box: the saved page keeps exactly the size set above.
    fig.savefig(OUT / f"seasonal_{name}.pdf")
    fig.savefig(OUT / f"seasonal_{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


with plt.rc_context(PAPER_STYLE):
    # Weight change: full text width; no legend, the caption explains the line and bands
    fig, ax = new_axes(TEXT_WIDTH, 185)
    ax.fill_between(bands.index, bands[0.05], bands[0.95], color=PALE_BLUE, lw=0)
    ax.fill_between(bands.index, bands[0.25], bands[0.75], color=MID_BLUE, lw=0)
    ax.plot(daily.index, daily["dw"], color=NAVY, lw=1.3)
    ax.axhline(0, color="#555555", lw=0.7)
    ax.set_ylabel("Hourly weight change (kg)", fontsize=11)
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    save(fig, "weight_change")

    # Weather: five figures grouped in one LaTeX figure (two on top, three below)
    weather = [("T", "temperature", r"Temperature ($^\circ$C)", LARGE),
               ("R", "rainfall", "Rainfall (mm per day)", LARGE),
               ("D", "dew_point", r"Dew point ($^\circ$C)", SMALL),
               ("P", "pressure", "Pressure (hPa)", SMALL),
               ("S", "solar_radiation", r"Solar radiation (W/m$^2$)", SMALL)]
    for col, name, label, size in weather:
        small = size == SMALL
        fig, ax = new_axes(*size)
        if col == "R":
            ax.bar(daily.index, daily[col], width=1, color=NAVY, lw=0)
        else:
            ax.plot(daily.index, daily[col], color=NAVY, lw=1.1)
        ax.set_ylabel(label, fontsize=9 if small else 10)
        ax.tick_params(labelsize=8 if small else 9)
        if small:
            fig.subplots_adjust(left=0.27, right=0.96, bottom=0.17, top=0.96)
        else:
            fig.subplots_adjust(left=0.17, right=0.96, bottom=0.16, top=0.96)
        save(fig, name)

print(f"Saved 6 figures: {len(daily)} days, {per_hive.index.get_level_values(0).nunique()} hives")
