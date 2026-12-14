# -*- coding: utf-8 -*-
"""Unconditional DM tests comparing H with H+W for the same model.

Saved out-of-sample predictions are used without retraining. For stochastic
models, squared errors are averaged across the ten fitted seeds at each hive
and forecast origin. Losses are then averaged across hives for every test
date and origin hour, giving 14 x 7 = 98 paired loss observations per test.
Use 04_Export_Manuscript_Tables.py for the current LaTeX presentation.
"""

from math import erfc, floor, sqrt
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd


from statistical_loss_inputs import (
    STOCHASTIC_MODELS,
    load_primary_predictions,
    multiseed_target_rows,
    seed_averaged_model_losses,
)


# %% 1. Settings: choose windows, models and output files
ROOT = Path(__file__).resolve().parents[1]
WINDOWS = ["early", "mid", "late"]
MODELS = [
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
    "LinearRegression": "Linear Regression",
    "ElasticNet": "Elastic Net",
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
    "FNN": "FNN",
    "LSTM": "LSTM",
    "TransformerEncoder": "Transformer Encoder",
    "TemporalFusionTransformer": "Temporal Fusion Transformer",
}

H = "HIVE_CORE"
HW = "HIVE_PLUS_WEATHER"
EXPECTED_HOURS = list(range(9, 16))
EXPECTED_T = 14 * len(EXPECTED_HOURS)
OUTPUT_DIR = ROOT / "07_Statistical_Tests" / "weather_information_dm_results"
RESULTS_FILE = OUTPUT_DIR / "weather_information_dm_results.csv"
VALIDATION_FILE = OUTPUT_DIR / "weather_information_dm_validation.csv"


# %% 2. Load losses and check identical H/HW targets, including every seed
def verify_h_hw_targets(frame, index, label):
    """Require identical H and H+W targets on an identical set of keys."""
    if frame.duplicated(["feature_block", *index]).any():
        raise RuntimeError(f"Duplicated prediction keys in {label}.")
    targets = frame.pivot(index=index, columns="feature_block", values="y_true")
    if set(targets.columns) != {H, HW} or targets[[H, HW]].isna().any().any():
        raise RuntimeError(f"H and H+W prediction keys differ in {label}.")
    if not np.allclose(targets[H], targets[HW], rtol=0.0, atol=1e-12):
        raise RuntimeError(f"H and H+W realized targets differ in {label}.")


@lru_cache(maxsize=1)
def load_multiseed_targets():
    """Load only the columns needed to validate multi-seed target pairing."""
    frame = multiseed_target_rows(ROOT)
    frame["date"] = frame["date"].dt.normalize()
    return frame


def load_losses(window):
    """Load and validate the common test loss panel for one window."""
    # The common loader checks files, configurations, dates and duplicate keys.
    predictions = load_primary_predictions(ROOT, window)
    required = {
        "model", "feature_block", "hive_id", "ts_hour", "date", "hour",
        "y_true", "squared_error",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise RuntimeError(f"Prediction files are missing columns: {missing}")

    predictions = predictions[
        predictions["model"].isin(MODELS)
        & predictions["feature_block"].isin({H, HW})
    ].copy()
    predictions["hive_id"] = predictions["hive_id"].astype("string").str.strip()
    predictions["ts_hour"] = pd.to_datetime(predictions["ts_hour"], errors="raise")
    predictions["date"] = pd.to_datetime(predictions["date"], errors="raise").dt.normalize()
    predictions["hour"] = pd.to_numeric(predictions["hour"], errors="raise").astype(int)
    predictions["squared_error"] = pd.to_numeric(
        predictions["squared_error"], errors="raise"
    )
    predictions["y_true"] = pd.to_numeric(predictions["y_true"], errors="raise")

    if predictions[["hive_id", "ts_hour", "date", "hour", "y_true", "squared_error"]].isna().any().any():
        raise RuntimeError(f"Missing prediction keys or losses in the {window} window.")
    if not (predictions["date"] == predictions["ts_hour"].dt.normalize()).all():
        raise RuntimeError(f"Date and timestamp disagree in the {window} window.")
    if not (predictions["hour"] == predictions["ts_hour"].dt.hour).all():
        raise RuntimeError(f"Hour and timestamp disagree in the {window} window.")

    verify_h_hw_targets(
        predictions,
        ["model", "hive_id", "ts_hour", "date", "hour"],
        f"primary predictions/{window}",
    )

    multiseed = load_multiseed_targets()
    multiseed = multiseed[
        multiseed["window"].eq(window)
        & multiseed["model"].isin(STOCHASTIC_MODELS)
        & multiseed["feature_block"].isin({H, HW})
    ].copy()
    verify_h_hw_targets(
        multiseed,
        ["model", "seed", "hive_id", "ts_hour", "date", "hour"],
        f"multi-seed predictions/{window}",
    )

    return seed_averaged_model_losses(ROOT, predictions, window)


# %% 3. Pair H and HW observations, then average across hives by date and hour
def pair_information_sets(losses, window, model):
    """Require H and H+W to use exactly the same hive-origin observations."""
    selected = losses[losses["model"].eq(model)].copy()
    keys = ["hive_id", "ts_hour", "date", "hour"]
    if selected.duplicated(["feature_block", *keys]).any():
        raise RuntimeError(f"Duplicated loss rows for {window}/{model}.")

    wide = selected.pivot(index=keys, columns="feature_block", values="squared_error")
    if set(wide.columns) != {H, HW} or wide[[H, HW]].isna().any().any():
        raise RuntimeError(f"H and H+W test rows are not aligned for {window}/{model}.")

    paired = wide.reset_index()
    grouped = (
        paired.groupby(["date", "hour"], sort=True, as_index=False)
        .agg(loss_h=(H, "mean"), loss_hw=(HW, "mean"), n_hives=("hive_id", "nunique"))
    )
    grouped["d"] = grouped["loss_h"] - grouped["loss_hw"]

    if len(grouped) != EXPECTED_T or grouped["date"].nunique() != 14:
        raise RuntimeError(f"Expected T=98 for {window}/{model}; found {len(grouped)}.")
    hours = grouped.groupby("date")["hour"].apply(list)
    if not hours.apply(lambda value: value == EXPECTED_HOURS).all():
        raise RuntimeError(f"Incomplete 09:00--15:00 grid for {window}/{model}.")
    return grouped, len(paired)


# %% 4. Compute the Bartlett HAC variance, DM statistic and MSE reduction
def bartlett_long_run_variance(values, bandwidth):
    """Scalar Bartlett HAC estimate with weights 1-j/(M+1)."""
    values = np.asarray(values, dtype=float)
    centered = values - values.mean()
    sample_size = len(centered)
    omega = float(np.dot(centered, centered) / sample_size)

    for lag in range(1, bandwidth + 1):
        gamma = float(np.dot(centered[lag:], centered[:-lag]) / sample_size)
        omega += 2.0 * (1.0 - lag / (bandwidth + 1.0)) * gamma

    if not np.isfinite(omega) or omega <= 0:
        raise RuntimeError(f"The Bartlett HAC variance is not positive: {omega}.")
    return omega


def dm_test(differential):
    """Two-sided unconditional DM test and constant-only GW identity."""
    d = np.asarray(differential, dtype=float)
    if not np.isfinite(d).all():
        raise RuntimeError("The loss differential contains non-finite values.")

    sample_size = len(d)
    bandwidth = floor(sqrt(sample_size))
    omega = bartlett_long_run_variance(d, bandwidth)
    dm = float(d.mean() / sqrt(omega / sample_size))
    gw = float(sample_size * d.mean() ** 2 / omega)
    if not np.isclose(gw, dm**2, rtol=1e-12, atol=1e-12):
        raise RuntimeError("Constant-only GW does not equal DM squared.")

    # The two-sided N(0,1) DM p-value equals the chi-square(1) GW p-value.
    p_value = float(erfc(abs(dm) / sqrt(2.0)))
    return {
        "T": sample_size,
        "bandwidth": bandwidth,
        "hac_long_run_variance": omega,
        "dm_statistic": dm,
        "gw_statistic": gw,
        "p_value_two_sided": p_value,
        "gw_equals_dm_squared": True,
    }


def compare(window, model, losses):
    grouped, n_hive_origins = pair_information_sets(losses, window, model)
    test = dm_test(grouped["d"])
    mse_h = float(grouped["loss_h"].mean())
    mse_hw = float(grouped["loss_hw"].mean())
    mean_d = float(grouped["d"].mean())

    result = {
        "window": window,
        "model": model,
        "T": test["T"],
        "bandwidth": test["bandwidth"],
        "mse_h": mse_h,
        "mse_hw": mse_hw,
        "mean_loss_differential": mean_d,
        "mse_reduction_pct": 100.0 * mean_d / mse_h,
        "dm_statistic": test["dm_statistic"],
        "gw_statistic": test["gw_statistic"],
        "p_value_two_sided": test["p_value_two_sided"],
        "lower_average_loss": "H+W" if mean_d > 0 else "H" if mean_d < 0 else "Tie",
    }
    validation = {
        "window": window,
        "model": model,
        "pairing_and_targets_match": True,
        "n_hive_origins": n_hive_origins,
        "n_seeds": 10 if model in STOCHASTIC_MODELS else 1,
        "losses_averaged_across_seeds": model in STOCHASTIC_MODELS,
        "T": test["T"],
        "bandwidth": test["bandwidth"],
        "hac_long_run_variance": test["hac_long_run_variance"],
        "gw_equals_dm_squared": test["gw_equals_dm_squared"],
    }
    return result, validation


# %% 5. Add within-window Holm-adjusted p-values to the saved results
def holm_adjusted(p_values):
    """Holm step-down adjustment applied within one test window."""
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    n_tests = len(values)
    adjusted = np.empty(n_tests, dtype=float)
    running = 0.0
    for rank, position in enumerate(order):
        running = max(running, (n_tests - rank) * values[position])
        adjusted[position] = min(running, 1.0)
    return adjusted


def add_holm(results):
    """Attach the within-window Holm-adjusted p-value to every comparison."""
    adjusted = results.copy()
    adjusted["p_value_holm"] = np.nan
    for window in WINDOWS:
        mask = adjusted["window"].eq(window)
        adjusted.loc[mask, "p_value_holm"] = holm_adjusted(
            adjusted.loc[mask, "p_value_two_sided"].to_numpy()
        )
    return adjusted


# %% 6. Run all comparisons and save CSVs (paper tables: script 04)
def main():
    result_rows = []
    validation_rows = []
    for window in WINDOWS:
        losses = load_losses(window)
        for model in MODELS:
            result, validation = compare(window, model, losses)
            result_rows.append(result)
            validation_rows.append(validation)

    results = add_holm(pd.DataFrame(result_rows))
    validation = pd.DataFrame(validation_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_FILE, index=False)
    validation.to_csv(VALIDATION_FILE, index=False)

    print("=" * 88)
    print("Unconditional DM test: H versus H+W")
    print("Squared losses | date-hour aggregation | Bartlett HAC | M=9")
    print("Positive DM favours H+W; negative DM favours H.")
    print("=" * 88)
    shown = results.copy()
    shown["model"] = shown["model"].map(MODEL_LABELS)
    print(shown[[
        "window", "model", "mse_h", "mse_hw", "mse_reduction_pct",
        "dm_statistic", "p_value_two_sided", "p_value_holm", "lower_average_loss",
    ]].to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved outputs in: {OUTPUT_DIR}")
    print("Run 04_Export_Manuscript_Tables.py for the manuscript LaTeX tables.")


if __name__ == "__main__":
    main()
