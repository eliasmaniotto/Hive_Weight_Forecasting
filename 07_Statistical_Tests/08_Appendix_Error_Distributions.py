"""Hive-level RMSE and MAE figures for all eight forecasting models.

Creates the best-model figure (window leader under H and HW) used in the main
text, and one appendix figure per test window with all eight models.
Uses only saved predictions and first checks that they reproduce the saved
RMSE and MAE of every fit. Keep alongside 07_Forecast_Error_Analysis.py.
Run in Spyder, or supply --project-root / --output-dir from a terminal.
"""

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

# Reuse the validation, seed-first metrics and export code of script 07.
main_figures = importlib.import_module("07_Forecast_Error_Analysis")
plt = main_figures.plt
MODELS, WINDOWS, BLOCKS = main_figures.MODELS, main_figures.WINDOWS, main_figures.BLOCKS
DETERMINISTIC, CASE_KEYS = main_figures.DETERMINISTIC, main_figures.CASE_KEYS
PLOT_LABELS = {**MODELS, "RandomForest": "RF", "TransformerEncoder": "TE"}
MODEL_TICKS = [PLOT_LABELS[model].replace(" ", "\n") for model in MODELS]
COLORS = [main_figures.BLUE, main_figures.GOLD]
FILLS = [main_figures.PALE_BLUE, "#F4E9C9"]
METRICS = {"rmse_mean": "RMSE", "mae_mean": "MAE"}
OBS_COLS = ["hive_id", "ts_hour", "date", "hour"]


def read_deterministic(root):
    """Saved forecasts and metrics of Linear Regression and Elastic Net (one fit)."""
    forecasts, scores = [], []
    for window in WINDOWS:
        folder = root / "06_Models/results/tabular" / f"run_{window}"
        frame = pd.read_csv(folder / "tabular_test_predictions_4h.csv", usecols=main_figures.COLS)
        metrics = (pd.read_csv(folder / "tabular_metrics_by_window_4h.csv")
                   .rename(columns={"test_RMSE": "rmse", "test_MAE": "mae"}))
        for part, store in ((frame, forecasts), (metrics, scores)):
            part = part.loc[part.model.isin(DETERMINISTIC)].assign(window=window, seed=42)
            store.append(part)
    return pd.concat(forecasts), pd.concat(scores)[CASE_KEYS + ["seed", "rmse", "mae", "n_test"]]


def load_predictions(root):
    """Load all fits; check seeds, common test samples and saved RMSE/MAE."""
    raw, reference = main_figures.read_stochastic_forecasts(root)
    forecasts, scores = read_deterministic(root)
    raw = pd.concat([raw, forecasts], ignore_index=True)
    reference = pd.concat([reference, scores], ignore_index=True)

    expected = {(w, m, b) for w in WINDOWS for m in MODELS for b in BLOCKS}
    if set(map(tuple, raw[CASE_KEYS].drop_duplicates().to_numpy())) != expected:
        raise ValueError("Incomplete eight-model/window/information-set coverage.")
    if reference.duplicated(CASE_KEYS + ["seed"]).any():
        raise ValueError("Duplicate reference metrics.")

    validated, metrics = [], []
    for window in WINDOWS:
        common = None
        for model in MODELS:
            for block in BLOCKS:
                case = raw.loc[(raw.window == window) & (raw.model == model) &
                               (raw.feature_block == block)].copy()
                main_figures.validate_predictions(case, {42} if model in DETERMINISTIC
                                                  else main_figures.SEEDS)
                # Every model and information set must forecast the same test rows.
                rows = (case.loc[case.seed == 42, OBS_COLS + ["y_true"]]
                        .sort_values(["hive_id", "ts_hour"]).reset_index(drop=True))
                if common is None:
                    common = rows
                elif (not rows[OBS_COLS].equals(common[OBS_COLS])
                      or not np.allclose(rows.y_true, common.y_true, atol=1e-6, rtol=0)):
                    raise ValueError(f"Test rows or targets differ for {window}/{model}/{block}.")
                case["error"] = case.y_true - case.y_pred
                per_seed = case.groupby("seed").error.agg(
                    n_test="size",
                    rmse=lambda e: np.sqrt(np.mean(e ** 2)),
                    mae=lambda e: np.mean(np.abs(e)),
                ).reset_index()
                metrics.append(per_seed.assign(window=window, model=model, feature_block=block))
                validated.append(case)
        print(f"Validated {window}: all eight models, both sets, matching samples.", flush=True)

    # Recomputed metrics must reproduce the saved ones, fit by fit.
    checks = pd.concat(metrics, ignore_index=True).merge(
        reference.rename(columns={"rmse": "saved_rmse", "mae": "saved_mae", "n_test": "saved_n_test"}),
        on=CASE_KEYS + ["seed"], how="left", validate="one_to_one")
    if checks.saved_rmse.isna().any() or not checks.n_test.eq(checks.saved_n_test).all():
        raise ValueError("Missing saved metrics or incorrect test counts.")
    if not np.allclose(checks[["rmse", "mae"]], checks[["saved_rmse", "saved_mae"]], atol=1e-6, rtol=0):
        raise ValueError("Saved RMSE or MAE does not reproduce.")
    checks = checks[CASE_KEYS + ["seed", "n_test", "rmse", "mae", "saved_rmse", "saved_mae"]]
    return pd.concat(validated, ignore_index=True), checks


def hive_metrics(predictions):
    """Hive metrics within each model and information set; never across them."""
    seed_parts, hive_parts = [], []
    for (model, block), frame in predictions.groupby(["model", "feature_block"], sort=False):
        per_seed, per_hive = main_figures.compute_hive_metrics(frame)
        seed_parts.append(per_seed.assign(model=model, feature_block=block))
        hive_parts.append(per_hive.assign(model=model, feature_block=block))
    return pd.concat(seed_parts, ignore_index=True), pd.concat(hive_parts, ignore_index=True)


def draw_information_pair(ax, part, metric, position, jitter_seed, point_size):
    """Draw H and HW side by side, with the same hive order and jitter."""
    for index, block in enumerate(BLOCKS):
        points = part.loc[part.feature_block == block].sort_values("hive_id")[metric].to_numpy()
        center = position + (-.18 if index == 0 else .18)
        color = COLORS[index]
        ax.boxplot([points], positions=[center], widths=.27, patch_artist=True,
                   showfliers=False, manage_ticks=False,
                   boxprops={"facecolor": FILLS[index], "edgecolor": color},
                   medianprops={"color": "#222222", "linewidth": 1.4},
                   whiskerprops={"color": color}, capprops={"color": color})
        jitter = np.random.default_rng(jitter_seed).uniform(-.075, .075, len(points))
        ax.scatter(center + jitter, points, s=point_size, color=color,
                   edgecolor="white", linewidth=.35, zorder=3)


def finish_comparison(fig, axes, labels, limits, bottom_margin, legend_labels):
    """Apply common axes and the bottom information-set legend."""
    for ax, (metric, label) in zip(axes, METRICS.items()):
        ax.set_ylabel(f"Hive-level {label} (kg)")
        ax.set_ylim(0, limits[metric])
        ax.set_xlim(-.6, len(labels) - .4)
        ax.grid(axis="y", color="#E5E5E5", linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(range(len(labels)), labels)
    handles = [Patch(facecolor=fill, edgecolor=color, label=label)
               for fill, color, label in zip(FILLS, COLORS, legend_labels)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .008), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, bottom_margin, 1, .995))


@plt.rc_context()
def draw_window(per_hive, window, output, limits):
    """All eight models in one window, H and HW side by side."""
    plt.rcParams.update({"font.size": 16.5, "axes.labelsize": 18,
                         "xtick.labelsize": 16, "ytick.labelsize": 16,
                         "legend.fontsize": 16.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(13.6, 7.1), sharex=True)
    part = per_hive.loc[per_hive.window == window]
    for ax, metric in zip(axes, METRICS):
        for index, model in enumerate(MODELS):
            draw_information_pair(ax, part.loc[part.model == model], metric, index,
                                  jitter_seed=42, point_size=18)
    finish_comparison(fig, axes, MODEL_TICKS, limits, bottom_margin=.065,
                      legend_labels=(r"$\mathit{H}$: hive only", r"$\mathit{HW}$: hive plus weather"))
    main_figures.save_figure(fig, output, f"hive_errors_{window}_all_models")


@plt.rc_context()
def draw_best_models(per_hive, selected, output, limits):
    """Window leader (lowest mean test RMSE) in each window, H and HW side by side."""
    # Computer Modern at the manuscript's font sizes; 80% of the 483 TeX-point text width.
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 11, "axes.labelsize": 11,
                         "xtick.labelsize": 11, "ytick.labelsize": 10, "legend.fontsize": 11,
                         "savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42})
    # RMSE panel only: the MAE panel shows the same pattern (hive_metrics.csv keeps both).
    fig, ax = plt.subplots(1, 1, figsize=(0.8 * 483 / 72.27, 0.8 * 3.0))
    axes = [ax]
    labels = []
    for index, row in enumerate(selected.itertuples(index=False)):
        part = per_hive.loc[(per_hive.window == row.window) & (per_hive.model == row.model)]
        labels.append(f"{row.window.capitalize()}\n{PLOT_LABELS[row.model]}")
        draw_information_pair(ax, part, "rmse_mean", index, jitter_seed=index, point_size=16)
    finish_comparison(fig, axes, labels, limits, bottom_margin=.12,
                      legend_labels=(r"$\mathit{H}$: hive-only", r"$\mathit{HW}$: hive-plus-weather"))
    # Keep the full canvas: tight bounding-box cropping would alter the width.
    for extension in ("pdf", "eps", "png"):
        fig.savefig(output / f"hive_errors_best_models.{extension}",
                    dpi=250, bbox_inches=None, facecolor="white")
    plt.close(fig)


def quartiles(column):
    """Named aggregations for the 25th, 50th and 75th percentiles of a column."""
    name = column.split("_")[0]
    return {f"{name}_p25": (column, lambda x: x.quantile(.25)),
            f"{name}_median": (column, "median"),
            f"{name}_p75": (column, lambda x: x.quantile(.75))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=main_figures.DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or (args.project_root / "07_Statistical_Tests"
                                 / "forecast_error_analysis" / "appendix_by_window")

    predictions, checks = load_predictions(args.project_root)
    per_seed, per_hive = hive_metrics(predictions)
    mean_rmse = checks.groupby(CASE_KEYS, as_index=False).agg(rmse_mean=("rmse", "mean"))
    selected = (mean_rmse.loc[mean_rmse.groupby("window").rmse_mean.idxmin()]
                .set_index("window").loc[list(WINDOWS)].reset_index())
    summary = per_hive.groupby(CASE_KEYS, as_index=False).agg(
        n_hives=("hive_id", "nunique"), n_observations=("n_observations", "sum"),
        n_seeds=("n_seeds", "first"), **quartiles("rmse_mean"), **quartiles("mae_mean"))

    output.mkdir(parents=True, exist_ok=True)
    checks.to_csv(output / "metric_reproduction_checks.csv", index=False)
    per_seed.to_csv(output / "hive_metrics_by_seed.csv", index=False)
    per_hive.to_csv(output / "hive_metrics.csv", index=False)
    summary.to_csv(output / "hive_error_summary.csv", index=False)
    selected.to_csv(output / "best_models_figure_selection.csv", index=False)

    # Same axis limits in every figure, so windows and models are comparable.
    limits = {metric: 1.08 * per_hive[metric].max() for metric in METRICS}
    draw_best_models(per_hive, selected, output, limits)
    for window in WINDOWS:
        draw_window(per_hive, window, output, limits)
    print(f"Verified {len(checks)} saved fits; plotted {len(per_hive)} "
          f"hive/model/set/window cases.\nFigures and tables saved in: {output}")


if __name__ == "__main__":
    main()
