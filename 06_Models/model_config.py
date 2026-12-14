"""Shared constants for the bee forecasting experiments.

Edit the two run scripts to choose windows, models, run mode, and device.
This file contains only definitions that are identical for every model.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "04_Model_Inputs"

HIVE_COL = "hive_id"
TIME_COL = "ts_hour"
TARGET_COL = "y_delta_w_sum_h4_central_9_15_until19"
LAT_COL = "latitude"
LON_COL = "longitude"

FORECAST_HOURS = list(range(9, 16))
HORIZON_HOURS = 4
LAST_TARGET_HOUR = 19
SEQUENCE_LENGTH = 25

RANDOM_STATE = 42
N_JOBS = -1

# Boundaries are train start, validation start, test start, and test end.
WINDOWS = {
    "early": (
        pd.Timestamp("2022-04-01"),
        pd.Timestamp("2022-05-16"),
        pd.Timestamp("2022-05-30"),
        pd.Timestamp("2022-06-12"),
    ),
    "mid": (
        pd.Timestamp("2022-04-15"),
        pd.Timestamp("2022-05-30"),
        pd.Timestamp("2022-06-13"),
        pd.Timestamp("2022-06-26"),
    ),
    "late": (
        pd.Timestamp("2022-04-29"),
        pd.Timestamp("2022-06-13"),
        pd.Timestamp("2022-06-27"),
        pd.Timestamp("2022-07-10"),
    ),
}


@dataclass
class ModelResult:
    """Common result returned by every fitted model."""

    test_rows: pd.DataFrame
    y_train: Any
    y_valid: Any
    y_test: Any
    p_train: np.ndarray
    p_valid: np.ndarray
    p_test: np.ndarray
    valid_rmse: float
    best_params: dict
    n_features: int
    model: Any


def rmse(y_true, y_pred):
    error = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(error**2)))


def select_windows(selection):
    """Return selected windows as (index, name, boundaries) records."""
    records = [(i, name, window) for i, (name, window) in enumerate(WINDOWS.items())]
    if selection is None or str(selection).lower() == "all":
        return records, "all"

    requested = [selection] if isinstance(selection, (str, int)) else list(selection)
    selected = []
    names = list(WINDOWS)
    for item in requested:
        if isinstance(item, str) and not item.strip().isdigit():
            name = item.lower().strip()
            if name not in WINDOWS:
                raise ValueError(f"Unknown window {item!r}; use {names}.")
            index = names.index(name)
        else:
            index = int(item)
            if index not in range(len(records)):
                raise ValueError(f"Window index must be between 0 and {len(records) - 1}.")
        selected.append(records[index])

    return selected, "_".join(record[1] for record in selected)
