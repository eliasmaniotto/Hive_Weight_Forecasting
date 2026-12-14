r"""Print table_computational_costs.tex from saved main-model results.

Run this file in the Python environment used for estimation (including TFT).
No training or predictions are run. Only the LaTeX table is written.
The manuscript needs \usepackage{booktabs}.

Recorded times exclude tuning but include preprocessing and prediction;
TFT also includes checkpoint checks and variable-selection extraction.
Size ranges cover the six reference configurations, using seed 42 for trees.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
OUTPUT_FILE = HERE / "table_computational_costs.tex"

MODELS = {
    "LR, EN": ("LinearRegression", "ElasticNet"),
    "RF": ("RandomForest",),
    "XGB": ("XGBoost",),
    "FNN": ("FNN",),
    "LSTM": ("LSTM",),
    "TE": ("TransformerEncoder",),
    "TFT": ("TemporalFusionTransformer",),
}
WINDOWS = ("early", "mid", "late")
BLOCKS = ("HIVE_CORE", "HIVE_PLUS_WEATHER")


def read_timings():
    """Read recorded durations, keeping unavailable seed-42 times missing."""
    paths = [MODEL_DIR / "results/seed_runs.csv",
             MODEL_DIR / "results/tft/seed_runs.csv"]
    runs = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    keys = ["window", "feature_block", "model", "seed"]
    if runs.duplicated(keys).any():
        raise ValueError("Duplicate model/window/information-set/seed runs.")
    runs["fit_seconds"] = pd.to_numeric(runs["fit_seconds"], errors="raise")
    recorded = runs["fit_seconds"].dropna()
    if not np.isfinite(recorded).all() or (recorded <= 0).any():
        raise ValueError("Recorded times must be finite and positive.")
    return runs


def model_sizes(model_name):
    """Count size in the six saved seed-42/reference configurations."""
    import model_outputs
    import tft_model

    sizes = []
    for window_id, window in enumerate(WINDOWS):
        for block in BLOCKS:
            if model_name == "TemporalFusionTransformer":
                path = MODEL_DIR / "results/tft" / window / block / "seed_42.pt"
                model, _, _ = tft_model.load_checkpoint(path, device="cpu")
            else:
                family = "sequential" if model_name in ("LSTM", "TransformerEncoder") else "tabular"
                folder = MODEL_DIR / "results" / family / f"run_{window}"
                model, _ = model_outputs.load_model(
                    folder, window_id, window, model_name, block, device="cpu"
                )

            if model_name in ("LinearRegression", "ElasticNet"):
                estimator = model.named_steps["model"]
                size = np.size(estimator.coef_) + np.size(estimator.intercept_)
            elif model_name == "RandomForest":
                size = sum(tree.tree_.n_leaves for tree in model.estimators_)
            elif model_name == "XGBoost":
                trees = model.get_booster().trees_to_dataframe()
                size = int(trees["Feature"].eq("Leaf").sum())
            else:
                # parameters() counts shared parameters once and excludes buffers.
                size = sum(p.numel() for p in model.parameters() if p.requires_grad)
            sizes.append(int(size))
            del model
    return sizes


def size_range(values):
    low, high = min(values), max(values)
    return f"{low:,}" if low == high else f"{low:,}--{high:,}"


def main():
    sys.path.insert(0, str(MODEL_DIR))
    runs = read_timings()
    rows = []
    for label, names in MODELS.items():
        seconds = runs.loc[runs["model"].isin(names), "fit_seconds"].dropna()
        mean_time = f"{seconds.mean():.1f}" if len(seconds) else "--"
        timed_runs = str(len(seconds)) if len(seconds) else "--"
        sizes = [size for name in names for size in model_sizes(name)]
        unit = "coefficients" if label == "LR, EN" else "parameters"
        if label in ("RF", "XGB"):
            unit = "leaves"
        size = f"{size_range(sizes)} {unit}"
        rows.append(f"{label} & {mean_time} & {timed_runs} & {size}" + r" \\")
        print(f"{label}: {mean_time} s; {timed_runs} timed runs; size {size}", flush=True)

    table = r"""\begin{table}[htbp]
\centering
\small
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{@{}lrrl@{}}
\toprule
Model & Mean time (s) & Timed runs & Model size \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\label{tab:computational_costs}
\end{table}
"""
    OUTPUT_FILE.write_text(table, encoding="utf-8")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
