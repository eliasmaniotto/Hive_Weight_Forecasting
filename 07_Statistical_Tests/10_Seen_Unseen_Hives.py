"""Count seen/unseen test hives and score saved forecasts; no models are fitted.

Run this file directly. Outputs go to seen_unseen_hives beside this script.
The standalone document seen_unseen_hives.tex contains both report tables.
--output-dir can select another report folder. Training-only and final-fit
(training + validation) membership are both reported. RMSE is computed within
each seed before averaging, as in the main forecasting-results table.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "06_Models"))
import model_config as cfg
import model_data as data

SPLITS = ("train", "validation", "test")
BLOCKS = {"HIVE_CORE": "H", "HIVE_PLUS_WEATHER": "HW"}
MODELS = {
    "LinearRegression": "LR", "ElasticNet": "EN", "RandomForest": "RF",
    "XGBoost": "XGB", "FNN": "FNN", "LSTM": "LSTM",
    "TransformerEncoder": "TE", "TemporalFusionTransformer": "TFT",
}
DETERMINISTIC = {"LinearRegression", "ElasticNet"}
SEEDS = {42, 0, 1, 2, 3, 4, 5, 6, 7, 8}
KEYS = ["hive_id", "ts_hour"]
CASES = ["window", "model", "feature_block"]
DEFINITIONS = ("train_only", "train_plus_validation")


def ordered(frame):
    frame = frame.copy()
    frame["hive_id"] = frame.hive_id.astype("string").str.strip()
    frame["ts_hour"] = pd.to_datetime(frame.ts_hour, errors="raise")
    if frame[KEYS].isna().any().any() or frame.hive_id.eq("").any():
        raise ValueError("Missing hive identifier or forecast time.")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate hive/forecast-origin observations.")
    return frame.sort_values(KEYS).reset_index(drop=True)


def check_sample(reference, candidate, target_column, label):
    candidate = ordered(candidate)
    if not reference[KEYS].equals(candidate[KEYS]):
        raise ValueError(f"Forecast-origin coverage differs: {label}")
    if not np.allclose(reference[cfg.TARGET_COL], candidate[target_column], rtol=1e-6, atol=1e-7):
        raise ValueError(f"Realized targets differ: {label}")
    return candidate


def read_samples():
    """Use the production complete-case and 25-hour-history rules, not raw IDs."""
    tab_features, seq_features = data.tabular_features(), data.sequential_features()
    samples, checks = {}, []
    for number, (window, bounds) in enumerate(cfg.WINDOWS.items()):
        print(f"Checking training/validation/test samples: {window}", flush=True)
        tabular = data.load_tabular_periods(number, window, bounds)
        sequential = data.load_sequence_periods(number, window, bounds)
        for split, tab, seq in zip(SPLITS, tabular, sequential):
            reference = None
            for block in BLOCKS:
                tab_rows = data.prepare_tabular(tab, tab_features["blocks"][block])[0]
                prepared = data.prepare_sequences(seq, block, seq_features)
                seq_rows = prepared[0]
                checks.append({"window": window, "split": split, "feature_block": block,
                               "tabular_origins": len(tab_rows), "sequential_origins": len(seq_rows),
                               "incomplete_histories_dropped": seq_rows.attrs["dropped_incomplete_histories"]})
                if reference is None:
                    reference = ordered(tab_rows)
                for candidate in (tab_rows, seq_rows):
                    check_sample(reference, candidate, cfg.TARGET_COL, f"{window}/{split}/{block}")
                del prepared
            samples[window, split] = reference
    return samples, pd.DataFrame(checks)


def describe_membership(samples):
    sizes, overlaps, memberships = [], [], []
    for window in cfg.WINDOWS:
        ids = {split: set(samples[window, split].hive_id) for split in SPLITS}
        train, valid, test = (ids[split] for split in SPLITS)
        final = train | valid
        for split in SPLITS:
            frame = samples[window, split]
            sizes.append({"window": window, "split": split, "hives": len(ids[split]),
                          "observations": len(frame), "first_origin": frame.ts_hour.min(),
                          "last_origin": frame.ts_hour.max()})
        overlaps.append({
            "window": window, "train_hives": len(train), "validation_hives": len(valid),
            "test_hives": len(test), "train_validation_shared": len(train & valid),
            "train_test_shared": len(train & test), "validation_test_shared": len(valid & test),
            "all_three_shared": len(train & valid & test), "validation_new_vs_train": len(valid - train),
            "test_unseen_vs_train": len(test - train), "test_unseen_vs_validation": len(test - valid),
            "test_validation_only": len((test & valid) - train), "final_fit_hives": len(final),
            "test_seen_final_fit": len(test & final), "test_unseen_final_fit": len(test - final),
        })
        counts = {split: samples[window, split].hive_id.value_counts() for split in SPLITS}
        for hive in sorted(train | valid | test):
            memberships.append({"window": window, "hive_id": hive,
                                **{f"in_{split}": hive in ids[split] for split in SPLITS},
                                **{f"n_{split}": int(counts[split].get(hive, 0)) for split in SPLITS}})
    return pd.DataFrame(sizes), pd.DataFrame(overlaps), pd.DataFrame(memberships)


def read_predictions():
    results = ROOT / "06_Models/results"
    columns = CASES + ["seed", *KEYS, "y_true", "y_pred"]
    frames = [pd.read_csv(folder / "seed_predictions.csv", usecols=columns,
                          dtype={"hive_id": "string"}) for folder in (results, results / "tft")]
    for window in cfg.WINDOWS:
        path = results / "tabular" / f"run_{window}" / "tabular_test_predictions_4h.csv"
        frame = pd.read_csv(path, dtype={"hive_id": "string"})
        frame = frame.loc[frame.model.isin(DETERMINISTIC)].copy()
        frame["window"], frame["seed"] = window, 42
        frames.append(frame[columns])
    predictions = pd.concat(frames, ignore_index=True)
    if predictions[columns].isna().any().any() or not np.isfinite(predictions[["y_true", "y_pred"]]).all().all():
        raise ValueError("Missing or non-finite saved forecasts.")
    if not np.equal(predictions.seed, np.floor(predictions.seed)).all():
        raise ValueError("Non-integer seed identifiers.")
    predictions["seed"] = predictions.seed.astype(int)
    expected = {(w, m, b) for w in cfg.WINDOWS for m in MODELS for b in BLOCKS}
    if set(predictions[CASES].itertuples(index=False, name=None)) != expected:
        raise ValueError("Expected all eight models, both information sets and three windows.")
    return predictions


def group_scores(rows, seen_ids):
    """Pool observations within a subgroup; an empty subgroup has undefined RMSE."""
    seen = rows.hive_id.isin(seen_ids)
    for subgroup, selected in (("all", rows), ("seen", rows.loc[seen]), ("unseen", rows.loc[~seen])):
        mse = float(np.mean((selected.y_true.to_numpy(float) - selected.y_pred.to_numpy(float)) ** 2)) if len(selected) else np.nan
        yield {"subgroup": subgroup, "hives": selected.hive_id.nunique(),
               "observations": len(selected), "mse": mse, "rmse": np.sqrt(mse)}


def score_predictions(predictions, samples):
    scored = []
    for (window, model, block), frame in predictions.groupby(CASES, sort=False):
        expected_seeds = {42} if model in DETERMINISTIC else SEEDS
        if set(frame.seed) != expected_seeds:
            raise ValueError(f"Incomplete seed coverage: {window}/{model}/{block}")
        train = set(samples[window, "train"].hive_id)
        final = train | set(samples[window, "validation"].hive_id)
        for seed, rows in frame.groupby("seed"):
            rows = check_sample(samples[window, "test"], rows, "y_true", f"{window}/{model}/{block}/{seed}")
            for definition, seen_ids in zip(DEFINITIONS, (train, final)):
                for score in group_scores(rows, seen_ids):
                    scored.append({"window": window, "model": model, "feature_block": block,
                                   "seed": seed, "seen_definition": definition, **score})
    per_seed = pd.DataFrame(scored)
    summary = per_seed.groupby(CASES + ["seen_definition", "subgroup"], as_index=False, sort=False).agg(
        n_seeds=("seed", "nunique"), hives=("hives", "first"), observations=("observations", "first"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"), mse_mean=("mse", "mean"))
    return per_seed, summary


def select_models(summary):
    """Use the same unrounded mean RMSE and reporting code as the main table."""
    spec = importlib.util.spec_from_file_location("hive_membership_reporting", HERE / "04_Export_Manuscript_Tables.py")
    reporting = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reporting)
    published = reporting.reporting_metrics()[
        ["window_name", "model", "feature_block", "report_RMSE"]
    ].rename(columns={"window_name": "window"})
    scores = summary.loc[summary.subgroup.eq("all") & summary.seen_definition.eq("train_plus_validation")]
    checked = scores.merge(published[CASES + ["report_RMSE"]], on=CASES, validate="one_to_one")
    if len(checked) != 48 or not np.allclose(checked.rmse_mean, checked.report_RMSE, atol=1e-7, rtol=1e-6):
        raise ValueError("The 48 full-test RMSEs do not reproduce the main results table.")
    best = published.loc[published.groupby(["window", "feature_block"]).report_RMSE.idxmin(), CASES + ["report_RMSE"]].copy()
    winners = published.loc[published.groupby("window").report_RMSE.idxmin(), CASES]
    winning_cases = set(winners.itertuples(index=False, name=None))
    best["best_in_window"] = [case in winning_cases for case in best[CASES].itertuples(index=False, name=None)]
    selected_scores = summary.merge(best[CASES + ["best_in_window"]], on=CASES, validate="many_to_one")
    max_difference = float((checked.rmse_mean - checked.report_RMSE).abs().max())
    return best, selected_scores, max_difference


def format_rmse(value):
    return "---" if pd.isna(value) else f"{value:.4f}"


def write_table(output, name, headers, rows, label):
    end = r" \\"
    lines = [r"\begin{table}[H]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}" + "l" * len(headers) + r"@{}}", r"\toprule",
             " & ".join(headers) + end, r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + end for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\label{" + label + "}", r"\end{table}", ""])
    for suffix in ("tex", "txt"):
        (output / f"{name}.{suffix}").write_text("\n".join(lines), encoding="utf-8")


def write_document(output):
    """Embed both tables so the article compiles without external input files."""
    preamble = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{amsmath}
\usepackage{booktabs}
\usepackage{float}
\renewcommand{\arraystretch}{1.15}
\begin{document}
\section*{Seen and Unseen Test Hives}
The final forecasting models are fitted on training and validation combined.
We distinguish test hives already present in this final fitting sample from
those not used in fitting. This is a descriptive comparison, not a test of
statistical independence between hives.

"""
    tables = ["table_hive_split_overlap", "table_seen_unseen_rmse"]
    contents = "\n".join((output / f"{name}.tex").read_text(encoding="utf-8") for name in tables)
    (output / "seen_unseen_hives.tex").write_text(
        preamble + contents + "\n\\end{document}\n", encoding="utf-8")


def write_reports(output, overlaps, selected):
    count_rows, rmse_rows, reply = [], [], ["Seen and unseen test hives", "",
        "We checked the hives actually used in the three splits, applying the same rules as the models.",
        "The key distinction is between the initial training sample and the final fitting sample:",
        "after hyperparameter selection, every model is refitted on training + validation.", ""]
    for row in overlaps.itertuples(index=False):
        count_rows.append([row.window.capitalize(), row.train_hives, row.validation_hives, row.test_hives,
                           row.test_unseen_vs_train, row.test_unseen_final_fit])
        reply.append(f"{row.window.capitalize()}: {row.train_hives} hives in training, {row.validation_hives} "
                     f"in validation and {row.test_hives} in test. Of the {row.test_hives} test hives, "
                     f"{row.test_unseen_vs_train} are absent from the initial training sample; "
                     f"{row.test_validation_only} of these appear in validation. "
                     f"So {row.test_unseen_final_fit} test hives are never used in the final fit.")
        part = selected.loc[selected.window.eq(row.window) & selected.best_in_window
                            & selected.seen_definition.eq("train_plus_validation")].set_index("subgroup")
        seen, unseen = part.loc["seen"], part.loc["unseen"]
        model, block = MODELS[seen.model], BLOCKS[seen.feature_block]
        rmse_rows.append([row.window.capitalize(), model, rf"$\mathit{{{block}}}$",
                          int(seen.hives), format_rmse(seen.rmse_mean), int(unseen.hives), format_rmse(unseen.rmse_mean)])
        scores = f"{model} ({block}): RMSE {seen.rmse_mean:.4f} kg on the {int(seen.hives)} seen hives"
        scores += (f" and {unseen.rmse_mean:.4f} kg on the {int(unseen.hives)} unseen hives." if unseen.hives
                   else "; there are no unseen hives, so their RMSE cannot be computed.")
        initial = selected.loc[selected.window.eq(row.window) & selected.best_in_window
                               & selected.seen_definition.eq("train_only")].set_index("subgroup")
        reply.extend([scores,
            f"Using the initial training sample alone as the reference instead: RMSE "
            f"{format_rmse(initial.loc['seen', 'rmse_mean'])} kg on seen and "
            f"{format_rmse(initial.loc['unseen', 'rmse_mean'])} kg on unseen hives.", ""])
    reply.extend([
        "The model shown in each window has the lowest unrounded mean test RMSE across H and HW.",
        "The RMSE of each group is computed separately for each seed and then averaged over the ten seeds;",
        "we do not score the averaged forecast. The code also saves the results for all eight",
        "models, both information sets, and the training-only reference.", "",
        "This check describes performance on hives not used in the final fit.",
        "It does not show statistical independence between hives; the unseen groups are also small",
        "and may differ from the seen hives. No models were refitted.", ""])
    (output / "seen_unseen_summary.txt").write_text("\n".join(reply), encoding="utf-8")
    write_table(output, "table_hive_split_overlap",
                ["Window", "Train", "Valid.", "Test", "New vs. train", "New vs. final fit"], count_rows,
                "tab:hive_split_overlap")
    write_table(output, "table_seen_unseen_rmse",
                ["Window", "Model", "Set", "Seen hives", "RMSE", "Unseen hives", "RMSE"], rmse_rows,
                "tab:seen_unseen_hives_rmse")
    write_document(output)
    (output / "README.txt").write_text(
        "SEEN AND UNSEEN TEST HIVES\n\n"
        "Start with seen_unseen_summary.txt and the two table_*.tex files (also saved as .txt).\n"
        "seen_unseen_hives.tex: standalone article containing both tables, ready to compile.\n"
        "hive_overlap.csv: split counts and overlap. split_sizes.csv: counts, observations and dates.\n"
        "hive_membership.csv: individual hive IDs in each split.\n"
        "rmse_all_models.csv: both membership definitions for all models and information sets.\n"
        "rmse_best_models.csv: the best model in each information set; best_in_window marks the overall winner.\n"
        "rmse_by_seed.csv: individual-seed scores. selected_models.csv: unrounded selection metrics.\n"
        "seen_definition=train_only compares with the initial training sample.\n"
        "seen_definition=train_plus_validation compares with the actual final fitting sample.\n"
        "Empty subgroups have missing RMSE, never zero. Deterministic models have one fit.\n"
        "All counts use valid origins after the production input filters.\n"
        "This is a descriptive check, not a test of independence or a spatially held-out experiment.\n"
        "No estimation, hyperparameter search or changes to the input/result files are performed.\n",
        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "seen_unseen_hives")
    args = parser.parse_args()
    if cfg.ROOT.resolve() != ROOT.resolve():
        raise RuntimeError("model_config belongs to another project; restart the Python/Spyder kernel.")
    samples, sample_checks = read_samples()
    sizes, overlaps, membership = describe_membership(samples)
    print("Checking saved predictions and calculating subgroup RMSE...", flush=True)
    per_seed, summary = score_predictions(read_predictions(), samples)
    best, selected, max_difference = select_models(summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"split_sizes": sizes, "hive_overlap": overlaps, "hive_membership": membership,
               "sample_validation": sample_checks, "rmse_by_seed": per_seed,
               "rmse_all_models": summary, "selected_models": best, "rmse_best_models": selected}
    for name, frame in outputs.items():
        frame.to_csv(args.output_dir / f"{name}.csv", index=False)
    write_reports(args.output_dir, overlaps, selected)
    (args.output_dir / "validation.json").write_text(json.dumps({
        "common_tabular_sequential_samples_verified": True, "seed_coverage_and_test_targets_verified": True,
        "reported_rmse_reproduced": 48, "max_rmse_difference": max_difference,
        "final_fit_membership": "train + validation", "models_retrained": False,
        "metric": "Mean of seed-specific subgroup RMSEs; not RMSE of averaged predictions",
    }, indent=2) + "\n", encoding="utf-8")
    print(overlaps.to_string(index=False), flush=True)
    print("\n" + (args.output_dir / "seen_unseen_summary.txt").read_text(encoding="utf-8"), flush=True)
    print(f"Reports saved in: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
