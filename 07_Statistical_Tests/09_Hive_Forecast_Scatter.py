"""Plot three RMSE-percentile hive examples in each test window.

Select distinct complete hives nearest the 25th, 50th and 75th percentiles
of RMSE of the ten-seed mean forecast across all 98 origins. Percentiles use
linear interpolation, with each eligible hive weighted equally. Select in
percentile order, breaking equal-distance ties by lower RMSE, then hive ID.
These illustrative cases do not replace all-hive metrics. No observations
within a selected hive are omitted or aggregated over time. No model is fitted.
"""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE.parent / "06_Models" / "results" / "seed_predictions.csv"
DEFAULT_OUTPUT = HERE / "forecast_hive_examples"
CASE_KEYS = ["window", "model", "feature_block", "hive_id"]
ORIGIN_KEYS = CASE_KEYS + ["date", "hour"]
SEEDS = frozenset([42, *range(9)])
WINDOW_STARTS = {"early": "2022-05-30", "mid": "2022-06-13", "late": "2022-06-27"}
CASES = (
    ("early", "TransformerEncoder", "HIVE_PLUS_WEATHER", "TE", "HW"),
    ("mid", "TransformerEncoder", "HIVE_CORE", "TE", "H"),
    ("late", "XGBoost", "HIVE_PLUS_WEATHER", "XGB", "HW"),
)
PERCENTILES = (25, 50, 75)


def load_origin_values(source):
    """Average only predictions across seeds, never across forecast origins."""
    wanted = pd.MultiIndex.from_tuples([case[:3] for case in CASES], names=CASE_KEYS[:3])
    columns = ORIGIN_KEYS + ["seed", "ts_hour", "y_true", "y_pred"]
    pieces = []
    for chunk in pd.read_csv(source, usecols=columns, chunksize=200_000):
        keep = pd.MultiIndex.from_frame(chunk[CASE_KEYS[:3]]).isin(wanted)
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
    if not pieces:
        raise ValueError("No saved predictions match the requested model/window cases.")
    predictions = pd.concat(pieces, ignore_index=True)
    predictions["date"] = pd.to_datetime(predictions["date"])
    predictions["ts_hour"] = pd.to_datetime(predictions["ts_hour"])
    if predictions[columns].isna().any().any() or not np.isfinite(predictions[["y_true", "y_pred"]]).all().all():
        raise ValueError("Missing or non-finite prediction values.")
    if predictions.duplicated(ORIGIN_KEYS + ["seed"]).any():
        raise ValueError("Duplicate hive/origin/seed predictions.")
    timestamps = predictions["date"] + pd.to_timedelta(predictions["hour"], unit="h")
    if not predictions["ts_hour"].eq(timestamps).all():
        raise ValueError("Forecast timestamp does not match its date and origin hour.")
    grouped = predictions.groupby(ORIGIN_KEYS, sort=True)
    if not grouped["seed"].agg(frozenset).map(lambda seeds: seeds == SEEDS).all():
        raise ValueError("Every origin must contain exactly seeds 0-8 and 42.")
    targets = grouped["y_true"].agg(["min", "max"])
    if ((targets["max"] - targets["min"]) > 1e-10).any():
        raise ValueError("Realized targets differ across seeds.")
    return grouped.agg(
        realized=("y_true", "first"), predicted=("y_pred", "mean"),
        n_seeds=("seed", "nunique"),
    ).reset_index()


def score_hives(origins):
    """Compute each hive's errors and check that all 98 origins are present."""
    score_rows = []
    for key, hive in origins.groupby(CASE_KEYS, sort=True):
        expected = pd.MultiIndex.from_product(
            [pd.date_range(WINDOW_STARTS[key[0]], periods=14), range(9, 16)], names=["date", "hour"]
        )
        actual = pd.MultiIndex.from_frame(hive[["date", "hour"]]).sort_values()
        complete = len(hive) == 98 and actual.equals(expected)
        realized = hive.realized.to_numpy()
        errors = realized - hive.predicted.to_numpy()
        total_variation = np.sum((realized - realized.mean()) ** 2)
        r2 = 1 - np.sum(errors ** 2) / total_variation if total_variation > 0 else np.nan
        rmse = np.sqrt(np.mean(errors ** 2))
        score_rows.append(dict(zip(CASE_KEYS, key)) | {
            "n_origins": len(hive), "eligible": complete and np.isfinite(rmse),
            "r2_mean_forecast": r2, "rmse_mean_forecast": rmse,
            "mae_mean_forecast": np.mean(np.abs(errors)),
        })
    return pd.DataFrame(score_rows)


def select_percentile_cases(origins):
    """Select distinct, complete hives nearest the 25th, 50th and 75th RMSE percentiles."""
    scores = score_hives(origins)
    selections = []
    for window, model, block, _, _ in CASES:
        ranked = scores.loc[
            scores.window.eq(window) & scores.model.eq(model)
            & scores.feature_block.eq(block) & scores.eligible
        ].sort_values(["rmse_mean_forecast", "hive_id"]).copy()
        if len(ranked) < 3:
            raise ValueError(f"Fewer than three complete hive series in {window}.")
        ranked["rmse_rank"] = np.arange(1, len(ranked) + 1)
        thresholds = ranked.rmse_mean_forecast.quantile(
            np.asarray(PERCENTILES) / 100, interpolation="linear"
        ).to_numpy()
        available = ranked.copy()
        for panel, (percentile, threshold) in enumerate(zip(PERCENTILES, thresholds), start=1):
            available["distance_to_percentile_rmse"] = abs(available.rmse_mean_forecast - threshold)
            chosen = available.sort_values(
                ["distance_to_percentile_rmse", "rmse_mean_forecast", "hive_id"]
            ).head(1).copy()
            chosen["panel"] = panel
            chosen["target_percentile"] = percentile
            chosen["percentile_rmse"] = threshold
            chosen["n_eligible_hives"] = len(ranked)
            chosen["selection_rule"] = (
                "Nearest distinct hive to the 25th/50th/75th RMSE percentiles "
                "of the ten-seed mean forecast; linear quantiles; "
                "ties: lower RMSE, then hive ID"
            )
            selections.append(chosen)
            available = available.drop(index=chosen.index)
        print(f"{window.capitalize()}: selected RMSE percentile examples among {len(ranked)} eligible hives.")
    selected = pd.concat(selections, ignore_index=True)
    selected_index = pd.MultiIndex.from_frame(selected[CASE_KEYS])
    keep = pd.MultiIndex.from_frame(origins[CASE_KEYS]).isin(selected_index)
    return origins.loc[keep].copy(), selected, scores


def build_scatter(values, selected):
    if len(values) != 882 or values.duplicated(CASE_KEYS + ["date", "hour"]).any():
        raise ValueError("Expected 882 distinct hive/origin pairs across nine panels.")
    if not values.n_seeds.eq(10).all() or not np.isfinite(values[["realized", "predicted"]]).all().all():
        raise ValueError("All plotted forecasts must be finite ten-seed means.")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(3, 3, figsize=(8.8, 7.4), sharex="row", sharey="row")
    fig.subplots_adjust(left=0.205, right=0.985, bottom=0.15, top=0.935, wspace=0.28, hspace=0.28)
    for row, (window, model, block, short_name, set_name) in enumerate(CASES):
        case = values.loc[values.window.eq(window)]
        selection = selected.loc[selected.window.eq(window)].sort_values("panel")
        if len(selection) != 3 or not case.model.eq(model).all() or not case.feature_block.eq(block).all():
            raise ValueError(f"Unexpected model or information set for {window}.")
        if selection.hive_id.nunique() != 3 or tuple(selection.target_percentile) != PERCENTILES:
            raise ValueError(f"Expected distinct 25th/50th/75th-percentile hives in {window}.")
        lower = min(0.0, case[["realized", "predicted"]].min().min())
        upper = max(0.0, case[["realized", "predicted"]].max().max())
        padding = max(0.05, (upper - lower) * 0.08)
        limits = (lower - padding, upper + padding)
        for ax, hive_id in zip(axes[row], selection.hive_id):
            hive = case.loc[case.hive_id.eq(hive_id)]
            if len(hive) != 98:
                raise ValueError(f"Expected 98 points for {window}/hive={hive_id}.")
            ax.plot(limits, limits, color="#A55745", linestyle="--", linewidth=1.05, zorder=2)
            points = ax.scatter(hive.realized, hive.predicted, s=14, color="#204A70",
                                edgecolors="white", linewidths=0.3, zorder=3)
            assert len(points.get_offsets()) == 98
            ax.set_xlim(limits)
            ax.set_ylim(limits)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(axis="both", labelleft=True, labelbottom=True, width=0.6, length=3)
            ax.grid(color="#E4E6E8", linewidth=0.45)
            ax.set_axisbelow(True)
        position = axes[row, 0].get_position()
        fig.text(0.09, (position.y0 + position.y1) / 2,
                 f"{window.capitalize()}\n{short_name}\n" + rf"$\mathit{{{set_name}}}$",
                 ha="center", va="center", fontsize=11, linespacing=1.35)
    for ax, percentile in zip(axes[0], PERCENTILES):
        position = ax.get_position()
        center = (position.x0 + position.x1) / 2
        fig.text(center, 0.965, f"RMSE: {percentile}th percentile", ha="center", va="center",
                 fontsize=10, fontweight="normal")
    fig.text(0.595, 0.095, "Realized four-hour target (kg)", ha="center", va="center", fontsize=11)
    handles = [
        Line2D([], [], color="#204A70", marker="o", linestyle="none", markersize=4, label="Forecast origins"),
        Line2D([], [], color="#A55745", linestyle="--", linewidth=1.05, label="Perfect agreement"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.595, 0.014),
               ncol=2, frameon=False, fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    origins = load_origin_values(args.source)
    values, selected, scores = select_percentile_cases(origins)
    fig = build_scatter(values, selected)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "forecast_hives_best_models_scatter"
    values.to_csv(stem.with_suffix(".csv"), index=False)
    selected.to_csv(args.output_dir / "selected_hives_scatter.csv", index=False)
    scores.to_csv(args.output_dir / "hive_scatter_selection_scores.csv", index=False)
    for extension in ("png", "pdf", "eps"):
        path = stem.with_suffix(f".{extension}")
        fig.savefig(path, format=extension, dpi=300, facecolor="white")
        print(path)
    plt.close(fig)
    latex = r"""\begin{figure}[H]
    \centering
    \includegraphics[width=\textwidth]{figs_Aug_26/forecast_hives_best_models_scatter.eps}
    \caption{\small Realized versus predicted four-hour targets for three hives
    in each test window: Early (top, TE, \textit{HW}), Mid (middle, TE, \textit{H}),
    and Late (bottom, XGB, \textit{HW}). From left to right, hives are selected nearest the
    25th, 50th, and 75th percentiles of hive-level RMSE for the model and
    information set specified for each row, among hives with all 98 forecast origins.
    Both selection RMSE and plotted predictions use the ten-seed mean forecast.
    Percentiles use linear interpolation; distinct hives are selected in
    percentile order, with ties broken by lower RMSE and then hive identifier.
    Each dot represents one forecast origin, and the dashed diagonal indicates
    perfect agreement. The horizontal and vertical axes report realized and
    predicted changes in kg, respectively. The window, model, and information
    set are indicated on the left. These examples illustrate lower, median, and higher
    forecast errors, rather than only the best-performing cases.}
    \label{fig:forecast_hives_scatter}
\end{figure}
"""
    stem.with_suffix(".tex").write_text(latex, encoding="utf-8")
    print(selected[["window", "target_percentile", "hive_id", "percentile_rmse", "rmse_mean_forecast"]].to_string(index=False))
    print("PASS: nine panels, 98 pairs each, full-window selection, no daily aggregation.")


if __name__ == "__main__":
    main()
