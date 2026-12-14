"""Check that a foundation model scored on our origins faces the comparison Table 8 uses.

For each window (early, mid, late) the script prints:

1. Whether the test origins rebuilt with prepare_sequences equal the loss-panel
   keys of every model, and whether their targets equal the saved y_true.
2. Whether each target equals the sum of the next four hourly changes (delta_w).
3. Whether the 25-hour context equals the tail of the clean long context (no look-ahead),
   and how much clean history each origin has. "<52" is the number of hive x origin
   pairs whose TTM context is padded.
4. The Table 8 RMSE and R2 recomputed from the saved forecasts, next to the saved values.

Run from this folder:  python verify_alignment.py   (prints only, writes nothing)
"""
import numpy as np
import pandas as pd

import common as C
from statistical_loss_inputs import (
    _read_multiseed_predictions,
    load_model_predictions,
    multiseed_target_rows,
)

HORIZON = 4          # the target sums the next four hourly changes
SHORT_CONTEXT = 25   # hours of history used by the paper's sequential models
TTM_MIN_CONTEXT = 52 # shortest pretrained TTM context


def check_keys_and_targets(window, origins, losses):
    """Same hive-hour keys in every model's losses, and the same targets as saved."""
    keys = set(zip(origins["hive_id"].astype(str), pd.to_datetime(origins["ts_hour"])))
    for (model, block), group in losses.groupby(["model", "feature_block"]):
        model_keys = set(zip(group["hive_id"], pd.to_datetime(group["ts_hour"])))
        assert model_keys == keys, f"{window} {model} {block}: keys differ ({len(model_keys ^ keys)} differ)"

    # The loss panel stores only squared errors, so compare with the multiseed y_true.
    saved = multiseed_target_rows(C.CODES)
    saved = saved[saved["window"].eq(window)].drop_duplicates(["hive_id", "ts_hour"])
    saved["hive_id"] = saved["hive_id"].astype(str)
    merged = origins.assign(
        hive_id=origins.hive_id.astype(str), ts_hour=pd.to_datetime(origins.ts_hour)
    ).merge(saved[["hive_id", "ts_hour", "y_true"]], on=["hive_id", "ts_hour"], suffixes=("", "_ms"))
    assert len(merged) == len(origins), "multiseed targets do not cover every origin"
    gap = np.abs(merged.y_true - merged.y_true_ms).max()
    assert gap < 1e-5, gap
    print(f"  keys identical for all 16 model x set groups; max |y - y_true(saved)| = {gap:.2e}")


def check_target_reconstruction(origins, series):
    """The target equals the sum of delta_w over t+1, ..., t+4 in the long panel."""
    rebuilt = []
    for hive, origin in zip(origins.hive_id, origins.ts_hour):
        times, values = series[hive]
        at = np.searchsorted(times, np.datetime64(origin))
        following = values[at + 1:at + 1 + HORIZON]
        consecutive = (len(following) == HORIZON
                       and times[at + HORIZON] - times[at] == np.timedelta64(HORIZON, "h"))
        rebuilt.append(following.sum() if consecutive else np.nan)
    rebuilt = np.asarray(rebuilt)
    print(f"  target = sum of next four delta_w: max gap {np.nanmax(np.abs(rebuilt - origins.y_true)):.2e}, "
          f"nan {np.isnan(rebuilt).sum()}")


def check_contexts(origins, context25, series):
    """The 25-hour context is the tail of the clean long context; count short histories."""
    lengths, mismatches = [], 0
    for i, (hive, origin) in enumerate(zip(origins.hive_id, origins.ts_hour)):
        context = C.clean_context(series, hive, origin)
        lengths.append(len(context))
        if len(context) < SHORT_CONTEXT or not np.allclose(context[-SHORT_CONTEXT:], context25[i], atol=1e-5):
            mismatches += 1
    lengths = np.asarray(lengths)
    print(f"  25-hour context mismatches with long panel: {mismatches}")
    print(f"  clean history length: min {lengths.min()}, p5 {np.percentile(lengths, 5):.0f}, "
          f"median {np.median(lengths):.0f}; <52: {(lengths < TTM_MIN_CONTEXT).sum()}, "
          f"<512: {(lengths < C.MAX_CONTEXT).sum()}")


def saved_reference(window):
    """Ten-seed mean RMSE and R2 saved by the model runners (seed models and TFT)."""
    columns = ["window", "model", "feature_block", "rmse_ref", "r2_ref"]
    seeds = pd.read_csv(C.CODES / "06_Models/results/seed_summary.csv").rename(
        columns={"rmse_mean": "rmse_ref", "r2_mean": "r2_ref"})
    tft = pd.read_csv(C.CODES / "06_Models/results/tft/tft_summary.csv").rename(
        columns={"test_RMSE_mean": "rmse_ref", "test_R2_mean": "r2_ref"})
    reference = pd.concat([seeds[columns], tft[columns]])
    return reference[reference.window.eq(window)].set_index(["model", "feature_block"])


def check_table8(window, losses):
    """Table 8 statistics recomputed from the saved forecasts: ten-seed mean of per-seed RMSE and R2."""
    forecasts = _read_multiseed_predictions(str(C.CODES.resolve()))
    forecasts = forecasts[forecasts["window"].eq(window)]
    per_seed = forecasts.groupby(["model", "feature_block", "seed"])[["squared_error", "y_true"]].apply(
        lambda g: pd.Series({
            "rmse": np.sqrt(g.squared_error.mean()),
            "r2": 1 - g.squared_error.sum() / ((g.y_true - g.y_true.mean()) ** 2).sum(),
        }))
    recomputed = per_seed.groupby(["model", "feature_block"]).mean()
    comparison = recomputed.join(saved_reference(window), how="inner")
    print(comparison.round(5).to_string())
    print(f"  max |RMSE - saved| = {np.abs(comparison.rmse - comparison.rmse_ref).max():.2e}, "
          f"max |R2 - saved| = {np.abs(comparison.r2 - comparison.r2_ref).max():.2e}")

    # Linear Regression and Elastic Net are single fits, so print their RMSE directly.
    single_fits = losses[losses.model.isin(["LinearRegression", "ElasticNet"])]
    print((single_fits.groupby(["model", "feature_block"]).squared_error.mean() ** 0.5).round(5).to_string())


def main():
    for window in ["early", "mid", "late"]:
        origins, context25 = C.test_origins(window)
        losses = load_model_predictions(C.CODES, window)
        losses["hive_id"] = losses["hive_id"].astype(str)
        print(f"\n===== {window}: {len(origins)} origins, {origins.hive_id.nunique()} hives, "
              f"{origins.date.min()} to {origins.date.max()}")
        check_keys_and_targets(window, origins, losses)
        series = C.series_index(C.long_history(window))
        check_target_reconstruction(origins, series)
        check_contexts(origins, context25, series)
        check_table8(window, losses)


if __name__ == "__main__":
    main()
