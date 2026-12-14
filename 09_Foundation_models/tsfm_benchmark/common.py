"""Shared helpers for the zero-shot foundation-model benchmark on the bee test samples.

Every origin, target and loss comes from the main pipeline code (06_Models/model_data.py and
07_Statistical_Tests/statistical_loss_inputs.py), imported unchanged, so the foundation
models are scored on exactly the rows and targets of Table 8.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODES = Path(__file__).resolve().parents[2]  # the local Codes folder
sys.path.insert(0, str(CODES / "06_Models"))
sys.path.insert(0, str(CODES / "07_Statistical_Tests"))

import model_config as cfg  # noqa: E402
import model_data as md  # noqa: E402

WINDOW_IDS = {"early": 0, "mid": 1, "late": 2}
MAX_CONTEXT = 512


def load_window(window_name):
    """Return the three long hourly panels of a window, as the model runner loads them."""
    window = cfg.WINDOWS[window_name]
    return md.load_sequence_periods(WINDOW_IDS[window_name], window_name, window)


def test_origins(window_name):
    """Test origins, the 25-hour delta_w history and the target, built by the main pipeline code."""
    _, _, test = load_window(window_name)
    features = md.sequential_features()
    rows, X_temporal, _, y, temporal = md.prepare_sequences(test, "HIVE_CORE", features)
    if temporal[0] != "delta_w":
        raise RuntimeError(f"First sequential channel is {temporal[0]}, expected delta_w")
    rows = rows[[cfg.HIVE_COL, cfg.TIME_COL, "date", "hour"]].copy()
    rows["y_true"] = y.astype(float)
    return rows.reset_index(drop=True), X_temporal[:, :, 0].astype(float)


def long_history(window_name):
    """All hourly delta_w of the window up to the end of the test period, one row per hive-hour.

    Train, validation and test panels are concatenated. Overlapping hours must agree, and
    every value at or before an origin is observed at or before that origin.
    """
    frames = load_window(window_name)
    panel = pd.concat(
        [f[[cfg.HIVE_COL, cfg.TIME_COL, "delta_w"]] for f in frames], ignore_index=True
    )
    panel["delta_w"] = pd.to_numeric(panel["delta_w"], errors="coerce")
    dup = panel.duplicated([cfg.HIVE_COL, cfg.TIME_COL], keep=False)
    if dup.any():
        spread = panel[dup].groupby([cfg.HIVE_COL, cfg.TIME_COL])["delta_w"].agg(
            lambda v: np.nanmax(v) - np.nanmin(v) if v.notna().any() else 0.0
        )
        if (spread.abs() > 1e-9).any():
            raise RuntimeError("Overlapping hours disagree across the window panels.")
    panel = panel.drop_duplicates([cfg.HIVE_COL, cfg.TIME_COL])
    return panel.sort_values([cfg.HIVE_COL, cfg.TIME_COL]).reset_index(drop=True)


def clean_context(series_by_hive, hive, ts, max_len=MAX_CONTEXT):
    """The longest run of consecutive hours with observed delta_w that ends at ts, capped.

    Returns the delta_w values in time order, the last one at ts.
    """
    times, values = series_by_hive[hive]
    end = np.searchsorted(times, np.datetime64(ts), side="right")  # index after ts
    if end == 0 or times[end - 1] != np.datetime64(ts):
        raise RuntimeError(f"Origin {hive} {ts} missing from the long panel.")
    start = end - 1
    while (
        start > 0
        and end - start < max_len
        and np.isfinite(values[start - 1])
        and times[start] - times[start - 1] == np.timedelta64(1, "h")
    ):
        start -= 1
    out = values[start:end]
    if not np.isfinite(out).all():
        raise RuntimeError(f"Non-finite value inside the context of {hive} {ts}.")
    return out


def series_index(panel):
    out = {}
    for hive, g in panel.groupby(cfg.HIVE_COL, sort=False):
        out[hive] = (
            g[cfg.TIME_COL].to_numpy(dtype="datetime64[ns]"),
            g["delta_w"].to_numpy(dtype=float),
        )
    return out
