"""Check saved pooling-ablation forecasts and print the merged manuscript table.

Run this file directly in Spyder or Python; no options are needed. It compares
attention with mean pooling for LSTM/TE and with the last state for LSTM,
using all three windows, both information sets and the ten original seeds.
Results go to pooling_ablation_comparisons/. No models are trained and no
hyperparameters are searched. The LaTeX table requires booktabs and float.

Use --input comparison.csv only to format an existing summary without
rechecking the predictions. Source and output paths can also be overridden.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE.parent / "06_Models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

import model_config as cfg


# %% 1. Saved inputs and the comparisons to report
# Default folder of the saved pooling-ablation forecasts (not included in this
# repository); pass --last-state-dir to read them from another folder.
ARCHIVE = HERE.parent / "archive" / "05_Models_2026-09-25" / "pooling_ablation"
WINDOWS = ("early", "mid", "late")
BLOCKS = {"HIVE_CORE": "H", "HIVE_PLUS_WEATHER": "HW"}
SEEDS = (42, 0, 1, 2, 3, 4, 5, 6, 7, 8)
CASE = ["window", "feature_block", "model", "seed"]
OBS = ["hive_id", "ts_hour", "date", "hour"]
VALUE_COLS = ["latitude", "longitude", "y_true", "y_pred"]
VARIANTS = (("LSTM", "mean"), ("LSTM", "last_state"), ("TransformerEncoder", "mean"))
ROW_END = r" \\"


# %% 2. Read and check saved predictions
def read_predictions(path, models, pooling=None):
    columns = CASE + OBS + VALUE_COLS + ([] if pooling is None else ["pooling"])
    parts = []
    for chunk in pd.read_csv(path, usecols=columns, dtype={"hive_id": "string"}, chunksize=100000):
        part = chunk.loc[chunk.model.isin(models)].copy()
        if pooling is not None and not part.pooling.eq(pooling).all():
            raise ValueError(f"Wrong pooling label in {path}; expected {pooling}.")
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def normalize_predictions(frame, model):
    frame = frame.loc[frame.model.eq(model), CASE + OBS + VALUE_COLS].copy()
    if frame.empty or frame.isna().any().any():
        raise ValueError(f"Missing prediction values for {model}.")
    frame["hive_id"] = frame.hive_id.astype("string").str.strip()
    frame["ts_hour"] = pd.to_datetime(frame.ts_hour, errors="raise")
    frame["date"] = pd.to_datetime(frame.date, errors="raise").dt.normalize()
    if frame.hive_id.eq("").any() or frame.duplicated(CASE + ["hive_id", "ts_hour"]).any():
        raise ValueError("Empty hive identifiers or duplicate prediction observations.")
    if not frame.date.equals(frame.ts_hour.dt.normalize()) or not np.array_equal(
        frame.hour.to_numpy(), frame.ts_hour.dt.hour.to_numpy()
    ) or not frame.hour.isin(cfg.FORECAST_HOURS).all():
        raise ValueError("Dates or forecast-origin hours are inconsistent.")
    if not frame.ts_hour.eq(frame.ts_hour.dt.floor("h")).all():
        raise ValueError("Forecast origins must be on the hour.")
    if not np.isfinite(frame[VALUE_COLS].to_numpy(float)).all():
        raise ValueError("Prediction or coordinate values are not finite.")
    expected = {(w, b, model, s) for w in WINDOWS for b in BLOCKS for s in SEEDS}
    if set(frame[CASE].itertuples(index=False, name=None)) != expected:
        raise ValueError(f"Expected all 60 window/set/seed cases for {model}.")
    for window, group in frame.groupby("window"):
        start, end = cfg.WINDOWS[window][2:]
        if not group.date.between(start, end).all():
            raise ValueError(f"Predictions fall outside the {window} test window.")
    return frame


# %% 3. Calculate paired metrics, then average across seeds
def scores(target, prediction):
    squared = np.square(prediction - target)
    denominator = np.square(target - target.mean()).sum()
    if denominator <= 0:
        raise ValueError("Cannot compute R2 for a constant target.")
    return {
        "rmse": float(np.sqrt(squared.mean())),
        "mae": float(np.abs(prediction - target).mean()),
        "r2": float(1 - squared.sum() / denominator),
    }


def paired_metrics(reference, alternative, model, pooling):
    reference = normalize_predictions(reference, model)
    alternative = normalize_predictions(alternative, model)
    aligned = reference.merge(
        alternative, on=CASE + OBS, how="outer", validate="one_to_one",
        suffixes=("_attention", "_alternative"), indicator=True,
    )
    if not aligned["_merge"].eq("both").all():
        raise ValueError("Observation identifiers differ from the current attention results.")
    for column in ("y_true", "latitude", "longitude"):
        if not np.allclose(aligned[column + "_attention"], aligned[column + "_alternative"],
                           rtol=0, atol=1e-6):
            raise ValueError(f"{column} differs from the current attention results.")
    rows = []
    for key, group in aligned.groupby(CASE, sort=False):
        n_origins = len(group[["date", "hour"]].drop_duplicates())
        if n_origins != 98:
            raise ValueError(f"Expected 98 date-hour groups for {key}, found {n_origins}.")
        row = dict(zip(CASE, key))
        # Preserve the original calculation using each file's serialized target.
        for suffix in ("attention", "alternative"):
            metrics = scores(group["y_true_" + suffix].to_numpy(), group["y_pred_" + suffix].to_numpy())
            row.update({name + "_" + suffix: value for name, value in metrics.items()})
        row.update(alternative=pooling, n_test=len(group), n_origins=n_origins)
        row["rmse_difference"] = row["rmse_alternative"] - row["rmse_attention"]
        row["attention_wins"] = row["rmse_attention"] < row["rmse_alternative"]
        rows.append(row)
    return pd.DataFrame(rows)


def check_saved_metrics(paired, path, model, alternative_suffix):
    saved = pd.read_csv(path)
    saved = saved.loc[saved.model.eq(model)].set_index(CASE).sort_index()
    calculated = paired.set_index(CASE).sort_index()
    if saved.index.has_duplicates or not calculated.index.equals(saved.index):
        raise ValueError(f"Saved paired-seed cases differ: {path}")
    for metric in ("rmse", "mae", "r2"):
        for current, original in (("attention", "attention"), ("alternative", alternative_suffix)):
            if not np.allclose(calculated[metric + "_" + current], saved[metric + "_" + original],
                               rtol=0, atol=1e-7):
                raise ValueError(f"Recomputed {metric} differs from the saved results: {path}")


def summarize(paired):
    return paired.groupby(CASE[:3] + ["alternative"], as_index=False).agg(
        rmse_attention=("rmse_attention", "mean"),
        rmse_alternative=("rmse_alternative", "mean"),
        rmse_difference=("rmse_difference", "mean"),
        rmse_difference_sd=("rmse_difference", "std"),
        attention_wins=("attention_wins", "sum"), n_seeds=("seed", "nunique"),
    )


def split_comparisons(summary):
    keys = CASE[:3] + ["alternative"]
    expected = {
        (window, block, model, alternative)
        for window in WINDOWS for block in BLOCKS
        for model, alternative in VARIANTS
    }
    actual = set(summary[keys].itertuples(index=False, name=None))
    if actual != expected or summary.duplicated(keys).any() or not summary.n_seeds.eq(10).all():
        raise ValueError("Expected 18 unique ten-seed comparisons across the three pooling variants.")
    return {
        "mean_pooling": summary.loc[summary.alternative.eq("mean")].copy(),
        "lstm_last_state": summary.loc[
            summary.model.eq("LSTM") & summary.alternative.eq("last_state")
        ].copy(),
    }


def compute_comparisons(attention_path, mean_dir, last_state_dir):
    print("Reading saved predictions; no model training or hyperparameter search.")
    attention = read_predictions(attention_path, ["LSTM", "TransformerEncoder"])
    mean = read_predictions(mean_dir / "no_attention_predictions.csv",
                            ["LSTM", "TransformerEncoder"], "no_attention")
    last = read_predictions(last_state_dir / "last_state_predictions.csv", ["LSTM"], "last_state")
    pieces = []
    for model, alternative in VARIANTS:
        use_mean = alternative == "mean"
        print(f"Checking observations and computing metrics: {model}, {alternative}.")
        paired = paired_metrics(attention, mean if use_mean else last, model, alternative)
        source = (mean_dir / "attention_ablation_paired_seeds.csv" if use_mean else
                  last_state_dir / "pooling_ablation_paired_seeds.csv")
        check_saved_metrics(paired, source, model, "no_attention" if use_mean else "last_state")
        pieces.append(paired)
    paired = pd.concat(pieces, ignore_index=True)
    return paired, summarize(paired)


# %% 4. Format the single manuscript table
def merged_rows(summary, *, bold_rmse=False):
    """Require complete cases and a common attention baseline before merging."""
    tables = split_comparisons(summary)
    columns = ["rmse_attention", "rmse_alternative", "rmse_difference"]
    if not np.isfinite(summary[columns].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite RMSE or difference.")
    if (summary[["rmse_attention", "rmse_alternative"]] < 0).any().any():
        raise ValueError("RMSE must be nonnegative.")
    if not np.allclose(summary.rmse_difference,
                       summary.rmse_alternative - summary.rmse_attention,
                       atol=1e-12, rtol=0):
        raise ValueError("Saved differences do not match the unrounded RMSEs.")
    keys = ["window", "model", "feature_block"]
    mean = tables["mean_pooling"].set_index(keys)
    last = tables["lstm_last_state"].set_index(keys)
    rows = []
    for window in ("early", "mid", "late"):
        for model, label in (("LSTM", "LSTM"), ("TransformerEncoder", "TE")):
            for block, set_label in (("HIVE_CORE", "H"), ("HIVE_PLUS_WEATHER", "HW")):
                key = (window, model, block)
                item = mean.loc[key]
                rmse_values = {3: item.rmse_attention, 4: item.rmse_alternative}
                final_rmse, final_delta = "---", "---"
                if model == "LSTM":
                    final = last.loc[key]
                    if not np.isclose(item.rmse_attention, final.rmse_attention,
                                      atol=1e-12, rtol=0):
                        raise ValueError(f"Different attention baselines for {key}.")
                    final_rmse = f"{final.rmse_alternative:.4f}"
                    final_delta = f"{final.rmse_difference:+.4f}"
                    rmse_values[6] = final.rmse_alternative
                row = [
                    window.capitalize(), label, set_label,
                    f"{item.rmse_attention:.4f}", f"{item.rmse_alternative:.4f}",
                    f"{item.rmse_difference:+.4f}", final_rmse, final_delta,
                ]
                if bold_rmse:
                    lowest = min(rmse_values.values())
                    for column, value in rmse_values.items():
                        if value == lowest:
                            row[column] = rf"\textbf{{{row[column]}}}"
                rows.append(row)
    return rows


def latex_table(rows):
    lines = [
        r"% Requires \usepackage{booktabs,float}",
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}lllrrrrr@{}}", r"\toprule",
        r"& & & \textbf{Attention} & \multicolumn{2}{c}{\textbf{Mean pooling}}"
        r" & \multicolumn{2}{c}{\textbf{Last hidden state}}" + ROW_END,
        r"\cmidrule(lr){5-6}\cmidrule(l){7-8}",
        r"\textbf{Window} & \textbf{Model} & \textbf{Set} & \textbf{RMSE}"
        r" & \textbf{RMSE} & $\Delta$\textbf{RMSE}"
        r" & \textbf{RMSE} & $\Delta$\textbf{RMSE}" + ROW_END,
        r"\midrule",
    ]
    for index, row in enumerate(rows):
        if index and index % 4 == 0:
            lines.append(r"\addlinespace")
        cells = row.copy()
        cells[0] = cells[0] if index % 4 == 0 else ""
        cells[2] = rf"$\mathit{{{cells[2]}}}$"
        for column in (5, 7):
            if cells[column] != "---":
                cells[column] = f"${cells[column]}$"
        lines.append(" & ".join(cells) + ROW_END)
    lines += [r"\bottomrule", r"\end{tabular}", r"\label{tab:pooling_ablation_merged}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# %% 5. Save the numerical comparisons and validation record
def write_comparison_reports(paired, summary, output, attention_path, mean_dir, last_state_dir):
    tables = split_comparisons(summary)
    paired.to_csv(output / "all_pooling_ablation_paired_seeds.csv", index=False)
    summary.to_csv(output / "all_pooling_ablation_comparison.csv", index=False)
    counts = []
    for name, table in tables.items():
        table.to_csv(output / f"{name}_comparison.csv", index=False)
        wins = int(table.rmse_difference.gt(0).sum())
        losses = int(table.rmse_difference.lt(0).sum())
        ties = int(table.rmse_difference.eq(0).sum())
        counts.append(dict(comparison=name, attention_lower_mean_rmse=wins,
                           alternative_lower_mean_rmse=losses, ties=ties, total=len(table)))
    pd.DataFrame(counts).to_csv(output / "comparison_counts.csv", index=False)
    report = {
        "attention_predictions": str(attention_path.resolve()),
        "mean_pooling_source": str(mean_dir.resolve()),
        "lstm_last_state_source": str(last_state_dir.resolve()),
        "unique_alternative_fits_verified": len(paired),
        "observation_seed_pairs_verified": int(paired.n_test.sum()),
        "date_hour_groups_per_fit": 98,
        "seeds_per_case": list(SEEDS),
        "target_and_coordinate_absolute_tolerance": 1e-6,
        "saved_metric_absolute_tolerance": 1e-7,
        "new_training_performed": False,
        "caption_variability": "Sample SD (ddof=1) of paired seed-specific alternative-minus-attention RMSE differences.",
        "comparisons": counts,
        "note": "12 mean-pooling and 6 LSTM last-state comparisons; the merged table is exported in the same run.",
    }
    (output / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


# %% 6. Run all reporting steps, without retraining
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention-predictions", type=Path,
                        default=MODELS_DIR / "results" / "seed_predictions.csv")
    parser.add_argument("--mean-dir", type=Path, default=HERE / "attention_ablation")
    parser.add_argument("--last-state-dir", type=Path, default=ARCHIVE)
    parser.add_argument("--input", type=Path,
                        help="Format this comparison CSV only; skip prediction checks and recomputation.")
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "pooling_ablation_comparisons")
    args = parser.parse_args(argv)
    if args.input is None:
        paired, summary = compute_comparisons(args.attention_predictions, args.mean_dir, args.last_state_dir)
    else:
        paired, summary = None, pd.read_csv(args.input)
        print("Formatting an existing summary; predictions are not rechecked.")
    rows = merged_rows(summary)
    latex = latex_table(merged_rows(summary, bold_rmse=True))
    readable = pd.DataFrame(rows, columns=[
        "Window", "Model", "Set", "Attention RMSE", "Mean RMSE", "Mean delta",
        "Last RMSE", "Last delta",
    ]).to_string(index=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if paired is not None:
        write_comparison_reports(paired, summary, args.output_dir,
                                 args.attention_predictions, args.mean_dir, args.last_state_dir)
    stem = args.output_dir / "table_pooling_ablation_merged"
    stem.with_suffix(".tex").write_text(latex, encoding="utf-8")
    stem.with_suffix(".txt").write_text(readable + "\n", encoding="utf-8")
    print(readable)
    print(f"\nSaved: {stem.with_suffix('.tex').resolve()}")
    print("Validated 18 source comparisons; exported 12 merged rows. No models rerun.")


if __name__ == "__main__":
    main()
