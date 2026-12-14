# -*- coding: utf-8 -*-
"""Validated seed-averaged loss inputs shared by DM and MCS."""

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_Models"))
import model_config as bc


AGGREGATION_KEYS = ["date", "hour"]
STOCHASTIC_MODELS = {
    "RandomForest",
    "XGBoost",
    "FNN",
    "LSTM",
    "TransformerEncoder",
    "TemporalFusionTransformer",
}
DETERMINISTIC_MODELS = {"LinearRegression", "ElasticNet"}
EXPECTED_SEEDS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 42}
FEATURE_BLOCKS = {"HIVE_CORE", "HIVE_PLUS_WEATHER"}
SAMPLE_KEYS = ["hive_id", "ts_hour"]
LOSS_COLUMNS = [
    "model",
    "feature_block",
    "hive_id",
    "ts_hour",
    "date",
    "hour",
    "squared_error",
]


def _read_config(path):
    """Read the two-column configuration saved by a model run."""
    config = pd.read_csv(path)
    return dict(zip(config["setting"].astype(str), config["value"].astype(str)))


def _expected_test_period(run_label):
    """Return the expected biological test window from model_config."""
    records, _ = bc.select_windows(run_label)
    if len(records) != 1:
        raise RuntimeError(f"Expected one window for run label {run_label}.")

    _, window_name, window = records[0]
    test_start, test_end = window[2], window[3]
    return window_name, pd.Timestamp(test_start), pd.Timestamp(test_end)


def load_primary_predictions(root, run_label):
    """Read and check the reference prediction files and run configurations."""
    tabular_run = Path(root) / "06_Models/results/tabular" / f"run_{run_label}"
    sequential_run = Path(root) / "06_Models/results/sequential" / f"run_{run_label}"

    prediction_files = [
        tabular_run / "tabular_test_predictions_4h.csv",
        sequential_run / "sequential_test_predictions_4h.csv",
    ]
    config_files = [
        tabular_run / "tabular_run_configuration_4h.csv",
        sequential_run / "sequential_run_configuration_4h.csv",
    ]

    for path in prediction_files + config_files:
        if not path.exists():
            raise FileNotFoundError(f"Missing input for {run_label}: {path}")

    tabular_config, sequential_config = map(_read_config, config_files)
    for setting in ["target_col", "forecast_hours", "prepared_input_folder"]:
        if tabular_config.get(setting) != sequential_config.get(setting):
            raise RuntimeError(
                f"Tabular/sequential configuration mismatch for {run_label}: {setting}"
            )

    predictions = pd.concat(
        [pd.read_csv(path, low_memory=False) for path in prediction_files],
        ignore_index=True,
    )
    required = {
        "model", "feature_block", "hive_id", "ts_hour", "date", "hour",
        "squared_error",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise RuntimeError(f"Prediction files are missing columns: {missing}")

    predictions = predictions[
        predictions["feature_block"].isin(FEATURE_BLOCKS)
    ].copy()
    predictions["date"] = pd.to_datetime(predictions["date"], errors="coerce")
    predictions["ts_hour"] = pd.to_datetime(predictions["ts_hour"], errors="coerce")
    predictions["hour"] = pd.to_numeric(predictions["hour"], errors="coerce")
    predictions["squared_error"] = pd.to_numeric(
        predictions["squared_error"], errors="coerce"
    )

    window_name, test_start, test_end = _expected_test_period(run_label)
    found_dates = predictions["date"].dropna()
    if found_dates.min() != test_start or found_dates.max() != test_end:
        raise RuntimeError(
            f"Predictions for {run_label} do not match the expected {window_name} "
            f"test period {test_start.date()} to {test_end.date()}."
        )

    duplicate_keys = ["model", "feature_block", "hive_id", "ts_hour"]
    if predictions.duplicated(duplicate_keys).any():
        raise RuntimeError(f"Duplicated predictions found for {run_label}.")

    counts = predictions.groupby(["model", "feature_block"]).size()
    if counts.nunique() != 1:
        raise RuntimeError(
            f"Models do not use the same test sample for {run_label}:\n{counts}"
        )

    return predictions


def load_model_predictions(root, run_label):
    """Return deterministic and ten-seed stochastic losses for one window."""
    predictions = load_primary_predictions(root, run_label)
    return seed_averaged_model_losses(root, predictions, run_label)


def aggregate_losses(predictions):
    """Average hive-level squared errors by date and forecast-origin hour."""
    return (
        predictions
        .groupby(AGGREGATION_KEYS + ["model", "feature_block"], as_index=False)
        .agg(squared_error=("squared_error", "mean"))
    )


@lru_cache(maxsize=1)
def _read_multiseed_predictions(root_string):
    """Read the ten-seed forecasts of the neural, RF and XGB models (cached)."""
    columns = [
        "window",
        "model",
        "feature_block",
        "seed",
        "hive_id",
        "ts_hour",
        "date",
        "hour",
        "y_true",
        "squared_error",
    ]
    model_dir = Path(root_string) / "06_Models"
    paths = [
        model_dir / "results" / "seed_predictions.csv",
        model_dir / "results/tft" / "seed_predictions.csv",
    ]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing multi-seed predictions: {path}")
    frame = pd.concat(
        [pd.read_csv(path, usecols=columns, low_memory=False) for path in paths],
        ignore_index=True,
    )
    frame["seed"] = pd.to_numeric(frame["seed"], errors="raise").astype(int)
    frame["hive_id"] = frame["hive_id"].astype("string").str.strip()
    frame["ts_hour"] = pd.to_datetime(frame["ts_hour"], errors="raise")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["hour"] = pd.to_numeric(frame["hour"], errors="raise").astype(int)
    frame["y_true"] = pd.to_numeric(frame["y_true"], errors="raise")
    frame["squared_error"] = pd.to_numeric(
        frame["squared_error"], errors="raise"
    )
    return frame


def multiseed_target_rows(root):
    """Return the same saved forecasts used for loss aggregation."""
    columns = [
        "window", "model", "feature_block", "seed", "hive_id", "ts_hour",
        "date", "hour", "y_true",
    ]
    return _read_multiseed_predictions(str(Path(root).resolve()))[columns].copy()


def _groups(frame):
    """Set of (model, feature_block) pairs present in a frame."""
    return set(
        frame[["model", "feature_block"]].drop_duplicates()
        .itertuples(index=False, name=None)
    )


def _check_seed_structure(selected, run_label):
    """Every stochastic model has all ten seeds, each on exactly the same test rows."""
    expected_groups = {
        (model, block)
        for model in STOCHASTIC_MODELS
        for block in FEATURE_BLOCKS
    }
    found_groups = _groups(selected)
    if found_groups != expected_groups:
        raise RuntimeError(
            f"Incomplete multi-seed predictions for {run_label}: "
            f"missing={sorted(expected_groups - found_groups)}"
        )

    duplicate_keys = ["model", "feature_block", "seed", *SAMPLE_KEYS]
    if selected.duplicated(duplicate_keys).any():
        raise RuntimeError(f"Duplicated multi-seed predictions for {run_label}.")

    for group, rows in selected.groupby(["model", "feature_block"]):
        seeds = set(rows["seed"].unique())
        if seeds != EXPECTED_SEEDS:
            raise RuntimeError(
                f"Unexpected seeds for {run_label}/{group}: {sorted(seeds)}"
            )
        counts = rows.groupby("seed").size()
        if counts.nunique() != 1:
            raise RuntimeError(
                f"Seed-specific test samples differ for {run_label}/{group}."
            )
        # Equal totals can hide different missing observations in different seeds.
        observation_counts = rows.groupby(SAMPLE_KEYS)["seed"].nunique()
        if not observation_counts.eq(len(EXPECTED_SEEDS)).all():
            raise RuntimeError(
                f"Seed-specific test keys differ for {run_label}/{group}."
            )


def _check_seed_values(selected, run_label):
    """Identifiers, targets and losses are present, finite, consistent and equal across seeds."""
    key_columns = ["hive_id", "ts_hour", "date", "hour", "y_true"]
    if selected[key_columns].isna().any().any():
        raise RuntimeError(f"Missing multi-seed identifiers or targets for {run_label}.")
    if not np.isfinite(selected[["y_true", "squared_error"]].to_numpy()).all():
        raise RuntimeError(f"Non-finite multi-seed targets or losses for {run_label}.")
    if selected["squared_error"].lt(0).any():
        raise RuntimeError(f"Negative squared errors for {run_label}.")
    if not selected["date"].eq(selected["ts_hour"].dt.normalize()).all():
        raise RuntimeError(f"Multi-seed date and timestamp disagree for {run_label}.")
    if not selected["hour"].eq(selected["ts_hour"].dt.hour).all():
        raise RuntimeError(f"Multi-seed hour and timestamp disagree for {run_label}.")

    target_range = (
        selected.groupby(["model", "feature_block", *SAMPLE_KEYS])["y_true"]
        .agg(lambda values: float(values.max() - values.min()))
    )
    if (target_range > 1e-10).any():
        raise RuntimeError(f"Targets differ across seeds for {run_label}.")


def _deterministic_losses(primary_predictions):
    """Losses of LR and EN (one run each) from the primary prediction files."""
    deterministic = primary_predictions[
        primary_predictions["model"].isin(DETERMINISTIC_MODELS)
    ][LOSS_COLUMNS + ["y_true"]].copy()
    deterministic["hive_id"] = (
        deterministic["hive_id"].astype("string").str.strip()
    )
    deterministic["ts_hour"] = pd.to_datetime(
        deterministic["ts_hour"], errors="raise"
    )
    return deterministic


def _check_combined_panel(combined, run_label):
    """The final panel is complete, finite, hourly and has every model/information set."""
    if combined[["hive_id", "ts_hour", "date", "hour", "y_true"]].isna().any().any():
        raise RuntimeError(f"Missing statistical identifiers or targets for {run_label}.")
    if combined["hive_id"].eq("").any():
        raise RuntimeError(f"Missing statistical hive identifiers for {run_label}.")
    if combined.duplicated(["model", "feature_block", *SAMPLE_KEYS]).any():
        raise RuntimeError(f"Duplicated statistical observations for {run_label}.")
    if not np.isfinite(combined[["y_true", "squared_error"]].to_numpy()).all():
        raise RuntimeError(f"Non-finite statistical targets or losses for {run_label}.")
    if combined["squared_error"].lt(0).any():
        raise RuntimeError(f"Negative squared errors for {run_label}.")
    if not pd.to_datetime(combined["date"]).eq(combined["ts_hour"].dt.normalize()).all():
        raise RuntimeError(f"Statistical date and timestamp disagree for {run_label}.")
    if not combined["hour"].eq(combined["ts_hour"].dt.hour).all():
        raise RuntimeError(f"Statistical hour and timestamp disagree for {run_label}.")
    if not combined["ts_hour"].eq(combined["ts_hour"].dt.floor("h")).all():
        raise RuntimeError(f"Non-hourly statistical forecast origins for {run_label}.")
    expected_models = STOCHASTIC_MODELS | DETERMINISTIC_MODELS
    expected_all_groups = {
        (model, block)
        for model in expected_models
        for block in FEATURE_BLOCKS
    }
    if _groups(combined) != expected_all_groups:
        raise RuntimeError(f"Incomplete statistical loss panel for {run_label}.")


def _check_same_rows_and_targets(combined, run_label):
    """All models and information sets are scored on the same rows with the same targets."""
    reference = None
    reference_targets = None
    for group, rows in combined.groupby(["model", "feature_block"]):
        ordered = rows.sort_values(SAMPLE_KEYS).reset_index(drop=True)
        keys = ordered[SAMPLE_KEYS]
        if reference is None:
            reference = keys
            reference_targets = ordered["y_true"].to_numpy()
        elif not keys.equals(reference):
            raise RuntimeError(
                f"Statistical test rows are misaligned for {run_label}/{group}."
            )
        # Neural targets can be serialized in float32; allow only that precision gap.
        if not np.allclose(ordered["y_true"], reference_targets, rtol=1e-6, atol=1e-7):
            raise RuntimeError(
                f"Targets differ across models or information sets for {run_label}/{group}."
            )


def seed_averaged_model_losses(root, primary_predictions, run_label):
    """Combine deterministic losses with ten-seed mean stochastic losses."""
    multiseed = _read_multiseed_predictions(str(Path(root).resolve()))
    selected = multiseed[
        multiseed["window"].eq(run_label)
        & multiseed["model"].isin(STOCHASTIC_MODELS)
        & multiseed["feature_block"].isin(FEATURE_BLOCKS)
    ].copy()
    _check_seed_structure(selected, run_label)
    _check_seed_values(selected, run_label)

    # Stochastic models: average the squared error over the ten seeds per hive-hour.
    stochastic = (
        selected.groupby(
            ["model", "feature_block", "hive_id", "ts_hour", "date", "hour"],
            as_index=False,
        )
        .agg(squared_error=("squared_error", "mean"), y_true=("y_true", "first"))
    )
    combined = pd.concat([_deterministic_losses(primary_predictions), stochastic], ignore_index=True)
    _check_combined_panel(combined, run_label)
    _check_same_rows_and_targets(combined, run_label)

    if not np.isfinite(combined["squared_error"]).all():
        raise RuntimeError(f"Non-finite statistical losses for {run_label}.")
    return combined[LOSS_COLUMNS]
