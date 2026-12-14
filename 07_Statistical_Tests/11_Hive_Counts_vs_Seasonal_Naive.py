# -*- coding: utf-8 -*-
"""Count test hives in which the window leader beats the seasonal naive.

This script is presentation-only: it reads saved out-of-sample forecasts and
model inputs, and does not fit models.

For each test window and information set (H, HW):
  1. The window leader's forecasts are read for every seed. The leader is
     fixed as in the manuscript figure: Transformer Encoder in Early and Mid,
     XGBoost in Late.
  2. Hive-level RMSE and MAE are computed separately for each seed and then
     averaged across the ten seeds, as in the hive-level error figure.
  3. The seasonal naive forecast, y_hat_{i,t} = y_{i,t-24}
     (column target_same_hour_l1d), is evaluated per hive on exactly the same
     hive-hour test observations.
  4. A hive is counted as beating the benchmark when the leader's seed-averaged
     metric is strictly lower than the seasonal naive's on that hive.

Outputs are written to 07_Statistical_Tests/hive_counts_vs_seasonal_naive.
Usage: python 11_Hive_Counts_vs_Seasonal_Naive.py [--root PATH_TO_Codes]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


WINDOWS = ("early", "mid", "late")
LEADERS = {"early": "TransformerEncoder", "mid": "TransformerEncoder", "late": "XGBoost"}
BLOCKS = {"HIVE_CORE": "H", "HIVE_PLUS_WEATHER": "HW"}
SEEDS = {42, 0, 1, 2, 3, 4, 5, 6, 7, 8}
HIVE_COL, TIME_COL = "hive_id", "ts_hour"
TARGET_COL = "y_delta_w_sum_h4_central_9_15_until19"
SEASONAL_COL = "target_same_hour_l1d"
KEYS = [HIVE_COL, TIME_COL]

# Counts reported in the manuscript text (Table C.2, "Beats" column).
EXPECTED_RMSE_BEATS = {
    ("early", "HIVE_CORE"): 34, ("early", "HIVE_PLUS_WEATHER"): 34,
    ("mid", "HIVE_CORE"): 36, ("mid", "HIVE_PLUS_WEATHER"): 32,
    ("late", "HIVE_CORE"): 33, ("late", "HIVE_PLUS_WEATHER"): 31,
}


def normalise_keys(frame):
    frame[HIVE_COL] = frame[HIVE_COL].astype("string").str.strip()
    frame[TIME_COL] = pd.to_datetime(frame[TIME_COL])
    return frame


def read_forecasts(root):
    """Read the ten-seed forecasts of all stochastic models, including TFT."""
    results = root / "06_Models" / "results"
    columns = ["window", "model", "feature_block", "seed", HIVE_COL, TIME_COL, "y_true", "y_pred"]
    frames = [
        pd.read_csv(folder / "seed_predictions.csv", usecols=columns, low_memory=False)
        for folder in (results, results / "tft")
    ]
    return normalise_keys(pd.concat(frames, ignore_index=True))


def read_seasonal(root, window):
    """Read the realised target and the seasonal naive forecast for a test window."""
    path = root / "04_Model_Inputs" / window / "tabular_test.csv"
    inputs = pd.read_csv(path, usecols=KEYS + [TARGET_COL, SEASONAL_COL], low_memory=False)
    inputs = normalise_keys(inputs)
    if inputs.duplicated(KEYS).any():
        raise RuntimeError(f"Duplicated hive-hour keys in {path}.")
    return inputs


def hive_metrics(frame, prediction_col):
    """Hive-level RMSE and MAE of one forecast."""
    error = frame["y_true"] - frame[prediction_col]
    grouped = error.groupby(frame[HIVE_COL])
    return pd.DataFrame({
        "n_observations": grouped.size(),
        "rmse": grouped.apply(lambda e: float(np.sqrt(np.mean(e**2)))),
        "mae": grouped.apply(lambda e: float(np.mean(np.abs(e)))),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Path to the Codes folder.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output folder (default: 07_Statistical_Tests/hive_counts_vs_seasonal_naive).")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "07_Statistical_Tests" / "hive_counts_vs_seasonal_naive"

    forecasts = read_forecasts(root)
    summary_rows, hive_rows = [], []

    for window in WINDOWS:
        model = LEADERS[window]
        seasonal = read_seasonal(root, window)
        for block, label in BLOCKS.items():
            part = forecasts[(forecasts["window"] == window)
                             & (forecasts["model"] == model)
                             & (forecasts["feature_block"] == block)]
            if set(part["seed"]) != SEEDS:
                raise RuntimeError(f"Missing or extra seeds for {window}/{model}/{block}.")
            if part.duplicated(["seed"] + KEYS).any():
                raise RuntimeError(f"Duplicated forecasts for {window}/{model}/{block}.")

            # Every seed must forecast the same hive-hour observations.
            seed_keys = part.groupby("seed")[KEYS].apply(lambda k: frozenset(map(tuple, k.values)))
            if seed_keys.nunique() != 1:
                raise RuntimeError(f"Seeds cover different observations: {window}/{model}/{block}.")

            # Leader: hive metrics per seed, then averaged across seeds.
            per_seed = (part.groupby("seed", group_keys=True)
                        .apply(lambda f: hive_metrics(f, "y_pred"), include_groups=False)
                        .reset_index())
            leader = per_seed.groupby(HIVE_COL).agg(
                n_observations=("n_observations", "first"),
                leader_rmse=("rmse", "mean"),
                leader_mae=("mae", "mean"),
            )

            # Seasonal naive on exactly the same observations.
            keys = part.loc[part["seed"] == min(SEEDS), KEYS + ["y_true"]]
            aligned = keys.merge(seasonal, on=KEYS, how="left", validate="one_to_one")
            if aligned[[TARGET_COL, SEASONAL_COL]].isna().any().any():
                raise RuntimeError(f"Seasonal naive missing for some test observations: {window}/{block}.")
            if not np.allclose(aligned["y_true"], aligned[TARGET_COL], atol=1e-10, rtol=0):
                raise RuntimeError(f"Forecast and input targets differ in {window}/{block}.")
            naive = hive_metrics(aligned, SEASONAL_COL).rename(
                columns={"rmse": "naive_rmse", "mae": "naive_mae"}).drop(columns="n_observations")

            hives = leader.join(naive, how="inner", validate="one_to_one")
            if len(hives) != len(leader):
                raise RuntimeError(f"Hive sets differ between leader and benchmark: {window}/{block}.")
            hives["beats_rmse"] = hives["leader_rmse"] < hives["naive_rmse"]
            hives["beats_mae"] = hives["leader_mae"] < hives["naive_mae"]

            beats_rmse = int(hives["beats_rmse"].sum())
            expected = EXPECTED_RMSE_BEATS.get((window, block))
            summary_rows.append({
                "window": window,
                "leader": model,
                "information_set": label,
                "test_hives": len(hives),
                "beats_seasonal_naive_rmse": beats_rmse,
                "beats_seasonal_naive_mae": int(hives["beats_mae"].sum()),
                "manuscript_count": expected,
                "matches_manuscript": expected == beats_rmse,
            })
            hive_rows.append(hives.reset_index().assign(
                window=window, leader=model, information_set=label))

    summary = pd.DataFrame(summary_rows)
    by_hive = pd.concat(hive_rows, ignore_index=True)
    by_hive = by_hive[["window", "leader", "information_set", HIVE_COL, "n_observations",
                       "leader_rmse", "naive_rmse", "beats_rmse",
                       "leader_mae", "naive_mae", "beats_mae"]]

    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "hive_counts_vs_seasonal_naive.csv", index=False)
    by_hive.to_csv(output / "hive_metrics_leader_vs_seasonal_naive.csv", index=False)

    print("Test hives in which the window leader beats the seasonal naive")
    print("(seed-averaged hive-level metric strictly below the benchmark's)\n")
    print(summary.to_string(index=False))
    if not summary["matches_manuscript"].all():
        print("\nWARNING: some RMSE counts differ from the manuscript.")
    print(f"\nSaved outputs in: {output}")


if __name__ == "__main__":
    main()
