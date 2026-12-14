"""Two paper diagnostics from saved test forecasts; no fitting or preprocessing.

Run directly in Spyder, or use --project-root and --output-dir from a terminal.
The best of the eight completed models is selected by mean test RMSE in each
window, across H and H+W. This is a descriptive, post-evaluation selection.
Ablation runs are not mixed into the final-model comparisons.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
WINDOWS = {
    "early": ("2022-05-30", "2022-06-12"),
    "mid": ("2022-06-13", "2022-06-26"),
    "late": ("2022-06-27", "2022-07-10"),
}
SEEDS = {42, 0, 1, 2, 3, 4, 5, 6, 7, 8}
MODELS = {
    "LinearRegression": "Linear Regression", "ElasticNet": "Elastic Net",
    "RandomForest": "Random Forest", "XGBoost": "XGBoost", "FNN": "FNN",
    "LSTM": "LSTM", "TransformerEncoder": "Transformer Encoder",
    "TemporalFusionTransformer": "TFT",
}
BLOCKS = {"HIVE_CORE": "H", "HIVE_PLUS_WEATHER": "H+W"}
DETERMINISTIC = {"LinearRegression", "ElasticNet"}
CASE_KEYS = ["window", "model", "feature_block"]
BLUE, PALE_BLUE, GOLD = "#1F4E79", "#DCE6EF", "#C49A2C"
COLS = ["model", "feature_block", "hive_id", "ts_hour", "date", "hour",
        "y_true", "y_pred"]


def read_model_ranking(root):
    """Read mean test RMSE for all eight models and both information sets."""
    results = root / "06_Models" / "results"
    columns = CASE_KEYS + ["rmse_mean"]
    parts = []
    for name in ("seed_summary.csv", "tft/tft_summary.csv"):
        scores = pd.read_csv(results / name)
        if not scores["n_seeds"].eq(10).all():
            raise ValueError(f"{name} must contain ten seeds per fit.")
        scores = scores.rename(columns={"test_RMSE_mean": "rmse_mean"})
        parts.append(scores[columns])
    for window in WINDOWS:
        folder = results / "tabular" / f"run_{window}"
        scores = pd.read_csv(folder / "tabular_metrics_by_window_4h.csv")
        scores = scores.loc[scores.model.isin(DETERMINISTIC)].copy()
        scores["window"] = window
        scores = scores.rename(columns={"test_RMSE": "rmse_mean"})
        parts.append(scores[columns])
    candidates = pd.concat(parts, ignore_index=True)
    expected = {(w, m, b) for w in WINDOWS for m in MODELS for b in BLOCKS}
    actual = set(map(tuple, candidates[CASE_KEYS].to_numpy()))
    if candidates.duplicated(CASE_KEYS).any() or actual != expected:
        raise ValueError("Expected exactly eight models and two information sets per window.")
    if not np.isfinite(candidates.rmse_mean).all():
        raise ValueError("A ranking metric is missing or non-finite.")
    return candidates


def read_stochastic_forecasts(root):
    """Load the main and TFT ten-seed forecasts with their saved metrics."""
    results = root / "06_Models" / "results"
    folders = (results, results / "tft")
    predictions = pd.concat([
        pd.read_csv(folder / "seed_predictions.csv", usecols=["window", "seed"] + COLS)
        for folder in folders
    ], ignore_index=True)
    references = pd.concat([
        pd.read_csv(folder / "seed_runs.csv").rename(
            columns={"test_RMSE": "rmse", "test_MAE": "mae"})
        for folder in folders
    ], ignore_index=True)
    return predictions, references


def read_and_select(root):
    """Select the lowest mean RMSE, then check its saved forecasts seed by seed."""
    candidates = read_model_ranking(root)
    best_indices = candidates.groupby("window").rmse_mean.idxmin()
    chosen = (candidates.loc[best_indices].set_index("window")
              .loc[list(WINDOWS)].reset_index())
    raw, references = read_stochastic_forecasts(root)
    frames = []
    for row in chosen.itertuples(index=False):
        deterministic = row.model in DETERMINISTIC
        if deterministic:
            folder = root / "06_Models/results/tabular" / f"run_{row.window}"
            frame = pd.read_csv(folder / "tabular_test_predictions_4h.csv", usecols=COLS)
            frame["window"], frame["seed"] = row.window, 42
        else:
            frame = raw.loc[raw.window == row.window].copy()
        frame = frame.loc[(frame.model == row.model) & (frame.feature_block == row.feature_block)].copy()
        validate_predictions(frame, {42} if deterministic else SEEDS)
        seed_rmse = frame.groupby("seed").apply(
            lambda x: np.sqrt(np.mean((x.y_true - x.y_pred) ** 2)), include_groups=False)
        if not np.isclose(seed_rmse.mean(), row.rmse_mean, atol=1e-6, rtol=0):
            raise ValueError(f"Saved mean RMSE does not reproduce: {row.window}/{row.model}.")
        if not deterministic:
            ref = references.loc[(references.window == row.window) &
                                 (references.model == row.model) &
                                 (references.feature_block == row.feature_block)]
            if ref.seed.duplicated().any() or set(ref.seed) != SEEDS:
                raise ValueError("The reference metrics have duplicate or missing seeds.")
            if not np.allclose(seed_rmse, ref.set_index("seed").loc[seed_rmse.index, "rmse"],
                               atol=1e-6, rtol=0):
                raise ValueError("A seed-specific RMSE does not reproduce its saved value.")
        # Recompute explicitly: older prediction files store the opposite sign.
        frame["error"] = frame.y_true - frame.y_pred
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), chosen, candidates


def validate_predictions(frame, seeds):
    if frame.empty or frame[COLS + ["seed"]].isna().any().any():
        raise ValueError("Missing prediction rows or required fields.")
    if not np.isfinite(frame[["y_true", "y_pred"]].to_numpy()).all():
        raise ValueError("Non-finite predictions or targets.")
    frame["ts_hour"] = pd.to_datetime(frame.ts_hour)
    frame["date"] = pd.to_datetime(frame.date)
    keys = ["hive_id", "ts_hour"]
    if frame.duplicated(keys + ["seed"]).any() or set(frame.seed) != seeds:
        raise ValueError("Duplicate observations or unexpected seeds.")
    grouped = frame.groupby(keys)
    if not grouped.seed.nunique().eq(len(seeds)).all():
        raise ValueError("Test observation coverage differs across seeds.")
    targets = grouped.y_true.agg(["min", "max"])
    if not np.allclose(targets["min"], targets["max"], atol=1e-12, rtol=0):
        raise ValueError("Realized targets differ across seeds.")
    if not frame.hour.eq(frame.ts_hour.dt.hour).all() or not frame.date.eq(frame.ts_hour.dt.normalize()).all():
        raise ValueError("Dates or origin hours disagree with timestamps.")
    start, end = WINDOWS[frame.window.iloc[0]]
    expected = {d + pd.Timedelta(hours=h) for d in pd.date_range(start, end) for h in range(9, 16)}
    if set(frame.ts_hour) != expected:
        raise ValueError("Expected all 98 date-hour origins within the stated test window.")


def compute_hive_metrics(predictions):
    """Each hive is evaluated separately for each fitted seed, then averaged."""
    rows = []
    for (window, hive, seed), part in predictions.groupby(["window", "hive_id", "seed"]):
        error = part.error.to_numpy()
        sse = np.sum(error ** 2)
        sst = np.sum((part.y_true - part.y_true.mean()) ** 2)
        rows.append({"window": window, "hive_id": hive, "seed": seed,
                     "n_observations": len(part), "rmse": np.sqrt(np.mean(error ** 2)),
                     "mae": np.mean(np.abs(error)), "bias": error.mean(), "sse": sse,
                     "r2": 1 - sse / sst if sst > 0 and len(part) > 1 else np.nan})
    per_seed = pd.DataFrame(rows)
    per_hive = per_seed.groupby(["window", "hive_id"], as_index=False).agg(
        n_observations=("n_observations", "first"), n_seeds=("seed", "nunique"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"), bias_mean=("bias", "mean"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"), sse_mean=("sse", "mean"))
    for value, name in [("sse_mean", "squared_error_share_pct"),
                        ("n_observations", "observation_share_pct")]:
        per_hive[name] = 100 * per_hive[value] / per_hive.groupby("window")[value].transform("sum")
    return per_seed, per_hive


def save_figure(fig, output, name):
    for extension in ["pdf", "eps", "png"]:
        fig.savefig(output / f"{name}.{extension}", dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def boxplot(ax, values, positions, showfliers=True):
    boxes = ax.boxplot(values, positions=positions, widths=0.5, patch_artist=True,
                      showfliers=showfliers,
                      boxprops={"edgecolor": BLUE, "linewidth": 1},
                      medianprops={"color": GOLD, "linewidth": 1.8},
                      whiskerprops={"color": BLUE}, capprops={"color": BLUE},
                      flierprops={"marker": ".", "markersize": 2, "markeredgecolor": "#969696"})
    for patch in boxes["boxes"]:
        patch.set_facecolor(PALE_BLUE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    ax.set_axisbelow(True)


def make_figures(predictions, selected, per_hive, output):
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    # All seed-specific residuals are shown; these are not ensemble errors.
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.2), sharey=True)
    for ax, window in zip(axes, WINDOWS):
        part = predictions.loc[predictions.window == window]
        groups = [part.loc[part.hour == h, "error"].to_numpy() for h in range(9, 16)]
        boxplot(ax, groups, list(range(9, 16)))
        ax.plot(range(9, 16), [x.mean() for x in groups], "o-", color=BLUE, markersize=3.5)
        ax.axhline(0, color="#333333", linestyle="--", linewidth=0.9)
        row = selected.loc[selected.window == window].iloc[0]
        ax.set_title(f"{window.capitalize()}\n{MODELS[row.model]} ({BLOCKS[row.feature_block]})")
        ax.set_xlabel("Forecast-origin hour")
        ax.set_xticks(range(9, 16), [f"{h:02d}" for h in range(9, 16)])
    axes[0].set_ylabel("Forecast error: realized - predicted (kg)")
    fig.legend(handles=[Line2D([0], [0], color=BLUE, marker="o", label="Mean error"),
                        Line2D([0], [0], color=GOLD, linewidth=2, label="Median error")],
               loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save_figure(fig, output, "forecast_errors_by_hour")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8))
    for ax, metric, title in zip(axes, ["rmse_mean", "r2_mean"],
                                 ["(a) RMSE across hives", r"(b) $R^2$ across hives"]):
        groups = [per_hive.loc[per_hive.window == w, metric].dropna().to_numpy() for w in WINDOWS]
        boxplot(ax, groups, [1, 2, 3], showfliers=False)
        for position, values in enumerate(groups, 1):
            # Jitter changes display positions only, never predictions or metrics.
            jitter = np.random.default_rng(position).uniform(-0.13, 0.13, len(values))
            ax.scatter(position + jitter, values, s=27, color=GOLD, edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_xticks([1, 2, 3], [f"{w.capitalize()}\n(n={len(x)})" for w, x in zip(WINDOWS, groups)])
        ax.set_title(title)
    axes[0].set_ylabel("Hive-level RMSE (kg)")
    axes[1].set_ylabel(r"Hive-level $R^2$")
    axes[1].axhline(0, color="#333333", linestyle="--", linewidth=0.9)
    descriptions = [f"{w.capitalize()}: {MODELS[r.model]} ({BLOCKS[r.feature_block]})"
                    for w in WINDOWS for r in selected.loc[selected.window == w].itertuples()]
    fig.text(0.5, 0.01, "\n".join(descriptions), ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    save_figure(fig, output, "hive_level_performance")


def summarize_errors(predictions, selected, per_hive):
    """Summarize the selected models by window and forecast-origin hour."""
    summary_rows, hour_rows = [], []
    for window in WINDOWS:
        hives = per_hive.loc[per_hive.window == window]
        pred = predictions.loc[predictions.window == window]
        valid_r2 = hives.r2_mean.dropna()
        summary_rows.append({"window": window, "n_hives": len(hives),
                             "n_observations": int(hives.n_observations.sum()),
                             "rmse_median": hives.rmse_mean.median(),
                             "r2_median": valid_r2.median(), "n_defined_r2": len(valid_r2),
                             "positive_r2_pct": 100 * (valid_r2 > 0).mean()})
        for hour, group in pred.groupby("hour"):
            hour_rows.append({"window": window, "hour": hour,
                              "n_observations": len(group.drop_duplicates(["hive_id", "ts_hour"])),
                              "n_seed_errors": len(group), "mean_error": group.error.mean(),
                              **{name: group.error.quantile(q) for name, q in
                                 [("min", 0), ("p25", .25), ("median", .5), ("p75", .75), ("max", 1)]}})
    summary = selected.merge(pd.DataFrame(summary_rows), on="window")
    return summary, pd.DataFrame(hour_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.project_root / "07_Statistical_Tests" / "forecast_error_analysis"

    print("Reading existing forecasts and validating the selected models...", flush=True)
    predictions, selected, ranking = read_and_select(args.project_root)
    per_seed, per_hive = compute_hive_metrics(predictions)
    summary, by_hour = summarize_errors(predictions, selected, per_hive)

    output.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(output / "model_selection_ranking.csv", index=False)
    summary.to_csv(output / "selected_models_and_summary.csv", index=False)
    per_seed.to_csv(output / "hive_metrics_by_seed.csv", index=False)
    per_hive.to_csv(output / "hive_metrics.csv", index=False)
    by_hour.to_csv(output / "errors_by_hour.csv", index=False)
    predictions[["window", "model", "feature_block", "hive_id", "ts_hour", "seed", "error"]].to_csv(
        output / "forecast_errors.csv", index=False)
    make_figures(predictions, selected, per_hive, output)
    (output / "figures_error_analysis.tex").write_text(r"""% Requires graphicx. Copy figures alongside the manuscript or adjust paths.
\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{forecast_errors_by_hour.pdf}
\caption{Forecast errors by origin hour for the model and information set with the lowest mean test RMSE in each window. Errors are realized minus predicted four-hour hive-weight changes; negative values indicate overprediction. Boxes show the interquartile range of the pooled seed-specific errors, gold lines show medians, and connected blue points show means. Whiskers extend to observations within 1.5 interquartile ranges of the box; more extreme errors are also displayed. Ten fitted seeds contribute equally. These descriptive distributions do not treat seeds or overlapping targets as independent replications.}
\label{fig:forecast_errors_by_hour}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{hive_level_performance.pdf}
\caption{Distribution of test performance across hives for the same selected models. Each point represents one hive: RMSE and $R^2$ are computed separately for each fitted seed and then averaged across seeds. All hives receive equal weight in the boxplots; their numbers of test observations may differ. The dashed line denotes $R^2=0$; negative values indicate an SSE exceeding the within-hive test-target variation. Hives with a constant test target have undefined $R^2$ and are excluded from that panel only. This is a descriptive heterogeneity analysis, not a test of independence across hives.}
\label{fig:hive_level_performance}
\end{figure}
""", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nCreated two figures in PDF, EPS and PNG, plus CSV data and LaTeX:\n{output}")


if __name__ == "__main__":
    main()
