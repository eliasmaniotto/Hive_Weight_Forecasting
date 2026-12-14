"""Reliability diagram of the window leaders, built from the saved ten-seed forecasts.

For each window, the leader of Table 5 under the information set where it is most accurate (TE with HW in
Early, TE with H in Mid, XGBoost with HW in Late) is averaged across its ten seeds for each hive and forecast
origin. We sort the pooled origins of the window into deciles of that forecast and plot the mean realized
four-hour change against the mean forecast in each decile, with the line of perfect calibration.
Also reported: the slope and intercept of an OLS regression of the realized change on the forecast, and the
share of origins where the forecast and the realized change have the same sign (a zero realized change counts
as a miss for any non-zero forecast). The test RMSE of the averaged forecasts is printed against Table 5 as a check.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figsize import set_size

CODES = Path(__file__).resolve().parents[2]  # the Codes folder
HERE = Path(__file__).resolve().parent
FIG_DIR = HERE.parent / "paper" / "figs_exhibits"
TEXTWIDTH_PT = 483.41216  # \textwidth from the compile log of main.tex
LEADERS = [("early", "TransformerEncoder", "HIVE_PLUS_WEATHER", "Early, TE ($\\mathit{HW}$)"),
           ("mid", "TransformerEncoder", "HIVE_CORE", "Mid, TE ($\\mathit{H}$)"),
           ("late", "XGBoost", "HIVE_PLUS_WEATHER", "Late, XGBoost ($\\mathit{HW}$)")]
STYLE = {"early": ("#1b6ca8", "o"), "mid": ("#c7782b", "s"), "late": ("#3a8f5c", "^")}
SEEDS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 42}


def leader_forecasts():
    cols = ["window", "model", "feature_block", "seed", "hive_id", "ts_hour", "y_true", "y_pred"]
    df = pd.read_csv(CODES / "06_Models/results/seed_predictions.csv", usecols=cols, low_memory=False,
                     float_precision="round_trip")
    out = {}
    for w, m, b, _ in LEADERS:
        part = df[df.window.eq(w) & df.model.eq(m) & df.feature_block.eq(b)]
        assert set(part.seed) == SEEDS, (w, m, b)
        g = part.groupby(["hive_id", "ts_hour"])
        assert (g.seed.nunique() == 10).all()
        assert (g.y_true.max() - g.y_true.min()).max() < 1e-9
        avg = g.agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")).reset_index()
        seed_rmse = part.assign(se=(part.y_true - part.y_pred) ** 2).groupby("seed").se.mean().pow(0.5).mean()
        out[w] = (avg, seed_rmse)
    return out


def summarize(avg):
    y, f = avg.y_true.to_numpy(), avg.y_pred.to_numpy()
    slope, intercept = np.polyfit(f, y, 1)
    sign = np.mean(np.sign(f) == np.sign(y))
    dec = pd.qcut(f, 10, labels=False)
    bins = avg.assign(dec=dec).groupby("dec").agg(f=("y_pred", "mean"), y=("y_true", "mean"))
    return dict(n=len(y), slope=slope, intercept=intercept, sign_share=sign, zero_y=int((y == 0).sum()),
                rmse_avg=float(np.sqrt(np.mean((y - f) ** 2)))), bins


def main():
    data = leader_forecasts()
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 10, "axes.labelsize": 10,
                         "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "pdf.fonttype": 42})
    w_in, _ = set_size(TEXTWIDTH_PT, fraction=0.6)
    fig, ax = plt.subplots(figsize=(w_in, w_in * 0.82))
    rows = []
    lo, hi = 0, 0
    for w, m, b, label in LEADERS:
        avg, seed_rmse = data[w]
        stats, bins = summarize(avg)
        rows.append(dict(window=w, model=m, block=b, seed_mean_rmse=seed_rmse, **stats))
        color, marker = STYLE[w]
        ax.plot(bins.f, bins.y, marker=marker, color=color, lw=1.1, ms=4, label=label)
        lo, hi = min(lo, bins.f.min(), bins.y.min()), max(hi, bins.f.max(), bins.y.max())
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.45", lw=0.8, ls="--", label="Perfect calibration")
    ax.axhline(0, color="0.85", lw=0.6, zorder=0)
    ax.axvline(0, color="0.85", lw=0.6, zorder=0)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Mean forecast four-hour change (kg)")
    ax.set_ylabel("Mean realized four-hour change (kg)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(pad=0.3)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "reliability_leaders.pdf")
    fig.savefig(HERE / "output" / "reliability_leaders.png", dpi=200)
    s = pd.DataFrame(rows)
    s.to_csv(HERE / "output" / "reliability_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
