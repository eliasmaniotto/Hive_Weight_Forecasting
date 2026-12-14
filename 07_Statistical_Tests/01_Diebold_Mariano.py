# -*- coding: utf-8 -*-
"""Pairwise Diebold-Mariano tests for the Early, Mid, and Late windows.

The script compares different model architectures using the same information
set. Same-model HIVE_CORE versus HIVE_PLUS_WEATHER comparisons are handled
separately by 03_Weather_Information_DM.py.

For stochastic models, squared errors are first averaged across ten seeds at
each test observation. Deterministic models retain their single loss. Losses
are then averaged across hives within each test date and forecast-origin hour.
A complete 14-day test window therefore supplies 14 x 7 = 98 observations.
Serial dependence is handled with a Bartlett HAC variance estimate and
standard-normal inference.
"""

from math import erfc, sqrt
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


from statistical_loss_inputs import (
    AGGREGATION_KEYS,
    aggregate_losses,
    load_model_predictions,
)


# %% 1. Settings: choose the windows and output folder
ROOT = Path(__file__).resolve().parents[1]
# Choose ["early"], ["mid"], ["late"], or all three labels.
MODEL_RUN_LABELS = ["early", "mid", "late"]

OUTPUT_DIR = ROOT / "07_Statistical_Tests" / "diebold_mariano_results"

FEATURE_BLOCKS = ["HIVE_CORE", "HIVE_PLUS_WEATHER"]
BANDWIDTH_POWER = 0.5

MODEL_ORDER = [
    "LinearRegression",
    "ElasticNet",
    "RandomForest",
    "XGBoost",
    "FNN",
    "LSTM",
    "TransformerEncoder",
    "TemporalFusionTransformer",
]
MODEL_LABELS = {
    "LinearRegression": "Linear Reg.",
    "ElasticNet": "Elastic Net",
    "RandomForest": "RF",
    "XGBoost": "XGB",
    "FNN": "FNN",
    "LSTM": "LSTM",
    "TransformerEncoder": "TE",
    "TemporalFusionTransformer": "TFT",
}
# %% 2. Load matching test samples, then average stochastic losses across seeds
def load_predictions(run_label):
    """Read the common, validated loss panel used by DM and MCS."""
    return load_model_predictions(ROOT, run_label)


# %% 3. Compute the DM statistic with Bartlett HAC variance
def normal_cdf(value):
    return 0.5 * erfc(-value / sqrt(2.0))


def bartlett_long_run_variance(values, bandwidth):
    """Estimate the long-run variance with Bartlett/Newey-West weights."""
    values = np.asarray(values, dtype=float)
    centered = values - values.mean()
    n = len(centered)
    variance = np.mean(centered**2)

    for lag in range(1, min(bandwidth, n - 1) + 1):
        weight = 1.0 - lag / (bandwidth + 1.0)
        autocovariance = np.dot(centered[lag:], centered[:-lag]) / n
        variance += 2.0 * weight * autocovariance

    return max(float(variance), 0.0)


def dm_test(loss_a, loss_b):
    """Test loss_a - loss_b; a positive statistic favours model b."""
    differential = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    differential = differential[np.isfinite(differential)]
    n_obs = len(differential)
    if n_obs < 5:
        raise RuntimeError("At least five common loss observations are required.")

    mean_differential = float(differential.mean())
    bandwidth = min(max(1, int(np.floor(n_obs**BANDWIDTH_POWER))), n_obs - 1)
    long_run_variance = bartlett_long_run_variance(differential, bandwidth)

    if long_run_variance <= 0:
        statistic = np.nan
        p_value = np.nan
    else:
        statistic = mean_differential / np.sqrt(long_run_variance / n_obs)
        p_value = 2.0 * (1.0 - normal_cdf(abs(statistic)))

    return {
        "n_obs": n_obs,
        "mean_loss_diff_a_minus_b": mean_differential,
        "dm_stat": statistic,
        "dm_bandwidth": bandwidth,
        "dm_long_run_variance": long_run_variance,
        "p_value_two_sided": p_value,
        "reject_equal_accuracy_10pct": bool(p_value < 0.10) if np.isfinite(p_value) else False,
        "reject_equal_accuracy_5pct": bool(p_value < 0.05) if np.isfinite(p_value) else False,
    }


# %% 4. Compare every model pair within H and within HW
def pairwise_dm(losses, run_label):
    """Compare every model pair separately inside each information set."""
    rows = []

    for feature_block in FEATURE_BLOCKS:
        block = losses[losses["feature_block"].eq(feature_block)]
        wide = block.pivot_table(
            index=AGGREGATION_KEYS,
            columns="model",
            values="squared_error",
            aggfunc="first",
        ).dropna(axis=0, how="any").sort_index()

        for model_a, model_b in combinations(sorted(wide.columns), 2):
            result = dm_test(wide[model_a], wide[model_b])
            mean_a = float(wide[model_a].mean())
            mean_b = float(wide[model_b].mean())
            rows.append({
                "run_label": run_label,
                "feature_block": feature_block,
                "loss_type": "squared_error",
                "loss_aggregation": "mean_stochastic_loss_across_10_seeds",
                "model_a": model_a,
                "model_b": model_b,
                "mean_loss_model_a": mean_a,
                "mean_loss_model_b": mean_b,
                "winner_by_mean_loss": model_a if mean_a < mean_b else model_b,
                **result,
            })

    return pd.DataFrame(rows)


# %% 5. Build the readable CSV matrices (paper LaTeX is handled by script 04)
def significance_stars(p_value):
    """Return conventional two-sided significance stars."""
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""


def dm_matrix(results, feature_block):
    """Return DM(row, column), reversing the sign when the saved order differs."""
    block = results[results["feature_block"].eq(feature_block)]
    if block.duplicated(["model_a", "model_b"]).any():
        raise RuntimeError(f"Duplicated DM comparison in {feature_block}.")
    comparisons = {
        (record.model_a, record.model_b): record
        for record in block.itertuples(index=False)
    }
    available = set(block["model_a"]).union(block["model_b"])
    models = [model for model in MODEL_ORDER if model in available]
    models.extend(sorted(available.difference(models)))
    matrix = pd.DataFrame("", index=models, columns=models)
    for model in models:
        matrix.loc[model, model] = "--"

    for row_model, column_model in combinations(models, 2):
        record = comparisons.get((row_model, column_model))
        sign = 1.0
        if record is None:
            record = comparisons.get((column_model, row_model))
            sign = -1.0
        if record is None:
            raise RuntimeError(f"Missing DM comparison: {row_model}, {column_model}")
        statistic = sign * float(record.dm_stat)
        stars = significance_stars(float(record.p_value_two_sided))
        matrix.loc[row_model, column_model] = (
            f"{statistic:.3f}{stars}" if np.isfinite(statistic) else "NA"
        )
    return matrix.rename(index=MODEL_LABELS, columns=MODEL_LABELS)


# %% 6. Run the selected windows and save results
def main():
    print("=" * 90)
    print("Diebold-Mariano tests by separate rolling window")
    print("=" * 90)

    combined = []
    for run_label in MODEL_RUN_LABELS:
        predictions = load_predictions(run_label)
        results = pairwise_dm(aggregate_losses(predictions), run_label)
        combined.append(results)

        run_dir = OUTPUT_DIR / f"run_{run_label}"
        run_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(run_dir / "diebold_mariano_results.csv", index=False)

        for feature_block in FEATURE_BLOCKS:
            dm_matrix(results, feature_block).to_csv(
                run_dir / f"dm_matrix_{feature_block.lower()}.csv", index_label="Model"
            )

        print(f"\nRun: {run_label}")
        print(results[[
            "feature_block", "model_a", "model_b", "winner_by_mean_loss",
            "dm_stat", "p_value_two_sided", "reject_equal_accuracy_5pct",
        ]].to_string(index=False))

    combined_dir = OUTPUT_DIR / "combined_separate_windows"
    combined_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(combined, ignore_index=True).to_csv(
        combined_dir / "diebold_mariano_results.csv", index=False
    )

    print(f"\nSaved Diebold-Mariano outputs in: {OUTPUT_DIR}")
    print("Run 04_Export_Manuscript_Tables.py for the manuscript LaTeX tables.")


if __name__ == "__main__":
    main()
