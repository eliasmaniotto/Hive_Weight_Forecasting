"""
08_Daily_Hive_Activity_Figure.py

Python version of Daily_Hive_Activity_Figure.m, drawn in the style of the other paper
figures (Computer Modern, navy and pale blue, embedded fonts, axes as in the
seasonal figures).

Daytime hive activity: for each day, the mean absolute hourly weight change pooled over
all hives and hourly observations from 09:00 to 19:00 UTC (pale line), and its trailing
seven-day moving average (navy line). The dashed line marks 10 July, the last day within
the forecasting windows. No legend: the caption explains the two lines.

The PDF is saved at the size it prints at (0.8 x the 483 pt text width), so LaTeX
includes it with no width option and never rescales the fonts.

Reads  ../01_Preliminaries/hourly_dataframe_new.csv
Writes figures_statistics_hives_and_weather/daily_hive_activity.pdf and .png
Run from this folder:  python 08_Daily_Hive_Activity_Figure.py
"""
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

logging.getLogger("fontTools").setLevel(logging.ERROR)

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "figures_statistics_hives_and_weather"
OUT.mkdir(parents=True, exist_ok=True)

TEXT_WIDTH = 483                      # TeX points; matplotlib inches = points / 72.27
WIDTH, HEIGHT = TEXT_WIDTH, 185         # same printed size as seasonal_weight_change
NAVY, PALE_LINE = "#1F4E79", "#9FB6C8"
SEASON = (pd.Timestamp("2022-04-01"), pd.Timestamp("2022-08-31"))
LAST_WINDOW_DAY = pd.Timestamp("2022-07-10")
PAPER_STYLE = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
               "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
               "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None,
               "axes.spines.top": False, "axes.spines.right": False}

# Cleaned hourly panel: daytime hours relevant to forecast origins and targets
panel = pd.read_csv(ROOT / "01_Preliminaries" / "hourly_dataframe_new.csv",
                    usecols=["ts_hour", "hour", "delta_w"], parse_dates=["ts_hour"])
panel = panel[panel["hour"].between(9, 19) & panel["delta_w"].notna()]

# Daily mean absolute change, pooled over hives and hours, and its trailing 7-day average
daily = panel["delta_w"].abs().groupby(panel["ts_hour"].dt.normalize()).mean().sort_index()
moving_average = daily.rolling(7, min_periods=1).mean()   # as movmean(x, [6 0], 'shrink')

with plt.rc_context(PAPER_STYLE):
    fig, ax = plt.subplots(figsize=(WIDTH / 72.27, HEIGHT / 72.27))
    ax.grid(axis="y", color="#E5E5E5", lw=0.6)
    ax.set_axisbelow(True)
    ax.plot(daily.index, daily, color=PALE_LINE, lw=0.8)
    ax.plot(moving_average.index, moving_average, color=NAVY, lw=1.3)
    ax.axvline(LAST_WINDOW_DAY, color="#737373", lw=0.8, ls="--")
    ax.set_xlim(*SEASON)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_ylabel("Absolute change (kg)", fontsize=11)
    ax.tick_params(labelsize=10)
    fig.subplots_adjust(left=0.1243, right=0.9776, bottom=0.1439, top=0.9414)
    fig.savefig(OUT / "daily_hive_activity.pdf")
    fig.savefig(OUT / "daily_hive_activity.png", dpi=300, facecolor="white")
    plt.close(fig)

print(f"Saved daily activity figure: {len(daily)} days, peak 7-day average "
      f"{moving_average.max():.3f} kg on {moving_average.idxmax():%d %b}, in {OUT}")
