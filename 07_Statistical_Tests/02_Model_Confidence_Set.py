# -*- coding: utf-8 -*-
"""Canonical Model Confidence Set tests for Early, Mid, and Late.

Models are compared separately inside HIVE_CORE and HIVE_PLUS_WEATHER using
the squared forecast error. Stochastic-model losses are first averaged across
ten seeds at each test observation; deterministic models retain their single
loss. Hive-level losses are then averaged by test date and forecast-origin
hour, leaving 14 x 7 = 98 observations in a complete window. The MCS uses the
studentized T_R statistic and elimination rule of Hansen, Lunde, and Nason
(2011), with a circular block bootstrap.
"""

from pathlib import Path

import numpy as np
import pandas as pd


from statistical_loss_inputs import (
    AGGREGATION_KEYS,
    aggregate_losses,
    load_model_predictions,
)


# %% 1. Settings: windows, confidence levels and bootstrap
ROOT = Path(__file__).resolve().parents[1]
# Choose ["early"], ["mid"], ["late"], or all three labels.
MODEL_RUN_LABELS = ["early", "mid", "late"]

OUTPUT_DIR = ROOT / "07_Statistical_Tests" / "model_confidence_set_results"

FEATURE_BLOCKS = ["HIVE_CORE", "HIVE_PLUS_WEATHER"]
CONFIDENCE_LEVELS = [0.90, 0.75]
BOOTSTRAP_REPLICATIONS = 5000
BLOCK_LENGTH = 7
RANDOM_STATE = 42


# %% 2. Load matching test samples and average losses
def load_predictions(run_label):
    """Read the common, validated loss panel used by DM and MCS."""
    return load_model_predictions(ROOT, run_label)


# %% 3. Draw circular bootstrap blocks and apply the MCS elimination rule
def circular_block_bootstrap_indices(n_obs, block_length, replications, rng):
    """Draw fixed-length blocks with circular wrapping."""
    indices = np.empty((replications, n_obs), dtype=int)

    for replication in range(replications):
        sampled = []
        while len(sampled) < n_obs:
            start = rng.integers(0, n_obs)
            sampled.extend((start + offset) % n_obs for offset in range(block_length))
        indices[replication] = sampled[:n_obs]

    return indices


def mcs_range_test(loss_matrix, alpha, seed):
    """Canonical MCS using studentized pairwise loss differentials."""
    complete_losses = loss_matrix.dropna(axis=0, how="any")
    current_models = list(complete_losses.columns)
    elimination_rows = []
    step = 0

    # Reuse the same bootstrap samples throughout the elimination sequence.
    rng = np.random.default_rng(seed)
    bootstrap_indices = circular_block_bootstrap_indices(
        len(complete_losses), BLOCK_LENGTH, BOOTSTRAP_REPLICATIONS, rng
    )

    while len(current_models) > 1:
        current_losses = complete_losses[current_models]
        n_obs = len(current_losses)
        if n_obs < 10:
            break

        values = current_losses.to_numpy(dtype=float)
        mean_losses = values.mean(axis=0)

        # d_ij is positive when model i has a larger average loss than model j.
        mean_differences = mean_losses[:, None] - mean_losses[None, :]

        # Bootstrap pairwise mean differentials under the equal-accuracy null.
        bootstrap_means = values[bootstrap_indices].mean(axis=1)
        centered_bootstrap_means = bootstrap_means - mean_losses
        bootstrap_differences = (
            centered_bootstrap_means[:, :, None]
            - centered_bootstrap_means[:, None, :]
        )
        standard_errors = np.sqrt(
            np.mean(bootstrap_differences ** 2, axis=0)
        )

        # Studentize the observed and bootstrap loss differentials.
        usable = standard_errors > np.finfo(float).eps
        observed_t = np.zeros_like(mean_differences)
        np.divide(
            mean_differences,
            standard_errors,
            out=observed_t,
            where=usable,
        )
        deterministic = (~usable) & (np.abs(mean_differences) > 0)
        observed_t[deterministic] = np.sign(mean_differences[deterministic]) * np.inf

        bootstrap_t = np.zeros_like(bootstrap_differences)
        np.divide(
            bootstrap_differences,
            standard_errors[None, :, :],
            out=bootstrap_t,
            where=usable[None, :, :],
        )

        observed_stat = float(np.max(np.abs(observed_t)))
        bootstrap_stats = np.max(np.abs(bootstrap_t), axis=(1, 2))
        # (1 + count) / (B + 1) keeps the bootstrap p-value strictly positive.
        p_value = float(
            (1.0 + np.sum(bootstrap_stats >= observed_stat))
            / (BOOTSTRAP_REPLICATIONS + 1.0)
        )

        # e_R removes the model with the worst standardized relative loss.
        elimination_scores = observed_t.max(axis=1)
        worst_position = int(elimination_scores.argmax())
        worst_model = current_models[worst_position]
        reject = p_value < alpha
        elimination_rows.append({
            "step": step,
            "n_obs": n_obs,
            "models_in_set": ", ".join(current_models),
            "worst_model": worst_model,
            "worst_model_mean_loss": float(mean_losses[worst_position]),
            "best_model_mean_loss": float(mean_losses.min()),
            "test_statistic": "T_R",
            "test_statistic_value": observed_stat,
            "worst_model_elimination_stat": float(
                elimination_scores[worst_position]
            ),
            "p_value": p_value,
            "alpha": alpha,
            "bootstrap_replications": BOOTSTRAP_REPLICATIONS,
            "block_length": BLOCK_LENGTH,
            "rejected_equal_predictive_ability": reject,
        })

        if not reject:
            break

        current_models.remove(worst_model)
        step += 1

    return current_models, pd.DataFrame(elimination_rows)


# %% 4. Run H and HW at each confidence level
def model_confidence_sets(losses, run_label):
    """Estimate the MCS separately for each information set."""
    summary_rows = []
    path_tables = []

    for feature_block in FEATURE_BLOCKS:
        block = losses[losses["feature_block"].eq(feature_block)]
        comparison_set = f"{run_label}__{feature_block}"
        loss_matrix = block.pivot_table(
            index=AGGREGATION_KEYS,
            columns="model",
            values="squared_error",
            aggfunc="first",
        ).dropna(axis=0, how="any").sort_index()

        if loss_matrix.shape[1] < 2:
            continue

        mean_losses = loss_matrix.mean().sort_values()
        for confidence_level in CONFIDENCE_LEVELS:
            alpha = 1.0 - confidence_level
            selected_models, path = mcs_range_test(
                loss_matrix,
                alpha=alpha,
                seed=RANDOM_STATE,
            )

            summary_rows.append({
                "comparison_set": comparison_set,
                "run_label": run_label,
                "feature_block": feature_block,
                "loss_type": "squared_error",
                "loss_aggregation": "mean_stochastic_loss_across_10_seeds",
                "mcs_method": "canonical_studentized_T_R",
                "confidence_level": confidence_level,
                "alpha": alpha,
                "n_obs": len(loss_matrix),
                "bootstrap_replications": BOOTSTRAP_REPLICATIONS,
                "block_length": BLOCK_LENGTH,
                "models_compared": ", ".join(loss_matrix.columns),
                "best_model_by_mean_loss": mean_losses.index[0],
                "best_mean_loss": float(mean_losses.iloc[0]),
                "mcs_models": ", ".join(selected_models),
                "n_models_in_mcs": len(selected_models),
            })

            if not path.empty:
                path.insert(0, "comparison_set", comparison_set)
                path.insert(1, "run_label", run_label)
                path.insert(2, "feature_block", feature_block)
                path.insert(3, "loss_type", "squared_error")
                path.insert(4, "confidence_level", confidence_level)
                path_tables.append(path)

    summary = pd.DataFrame(summary_rows)
    paths = pd.concat(path_tables, ignore_index=True) if path_tables else pd.DataFrame()
    return summary, paths


# %% 5. Save window-specific and combined CSVs (paper tables: script 04)
def main():
    print("=" * 90)
    print("Model Confidence Set tests by separate rolling window")
    print("=" * 90)

    combined_summaries = []
    combined_paths = []

    for run_label in MODEL_RUN_LABELS:
        predictions = load_predictions(run_label)
        summary, paths = model_confidence_sets(
            aggregate_losses(predictions), run_label
        )
        combined_summaries.append(summary)
        if not paths.empty:
            combined_paths.append(paths)

        run_dir = OUTPUT_DIR / f"run_{run_label}"
        run_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(run_dir / "model_confidence_set_summary.csv", index=False)
        paths.to_csv(run_dir / "model_confidence_set_elimination_paths.csv", index=False)

        print(f"\nRun: {run_label}")
        print(summary.to_string(index=False))

    combined_dir = OUTPUT_DIR / "combined_separate_windows"
    combined_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(combined_summaries, ignore_index=True).to_csv(
        combined_dir / "model_confidence_set_summary.csv", index=False
    )
    if combined_paths:
        pd.concat(combined_paths, ignore_index=True).to_csv(
            combined_dir / "model_confidence_set_elimination_paths.csv", index=False
        )

    print(f"\nSaved Model Confidence Set outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
