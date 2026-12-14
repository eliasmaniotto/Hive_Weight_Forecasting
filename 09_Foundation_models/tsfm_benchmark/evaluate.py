"""Score the zero-shot foundation-model forecasts against the paper's models and benchmarks.

Losses of our models come from load_model_predictions (ten-seed mean squared error per
origin for the stochastic models). DM tests use his aggregate_losses (mean across hives within
each date and origin hour) and his dm_test (Bartlett HAC, bandwidth n^0.5), unchanged. The two
benchmarks are rebuilt as in 04_Export_Manuscript_Tables.py: zero change, and the same-hour
target of the previous day (target_same_hour_l1d).

dm_test(a, b) tests loss_a - loss_b, so with a = foundation model a positive statistic means
the paper's model or benchmark is more accurate.

Run from this folder:  python evaluate.py --pred_dir <folder written by run_tsfm.py>
Writes <pred_dir>/evaluation/accuracy_summary.csv, dm_tsfm_vs_models.csv and
dm_chronos2_weather.csv.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from statistical_loss_inputs import aggregate_losses, load_model_predictions

# The DM test, loaded from the statistical-tests folder without running its main block.
_spec = importlib.util.spec_from_file_location("dm", C.CODES / "07_Statistical_Tests/01_Diebold_Mariano.py")
_dm_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dm_module)
dm_test = _dm_module.dm_test

KEYS = ["hive_id", "ts_hour"]
WINDOWS = ["early", "mid", "late"]
TSFM_SUFFIX = " | TSFM"
RESULTS = C.CODES / "06_Models/results"


def table8_rmse(window):
    """Saved test RMSE of every paper model in a window, indexed by (model, feature_block)."""
    seed_models = pd.read_csv(RESULTS / "seed_summary.csv")
    tft = pd.read_csv(RESULTS / "tft/tft_summary.csv").rename(columns={"test_RMSE_mean": "rmse_mean"})
    linear = pd.read_csv(RESULTS / f"tabular/run_{window}/tabular_metrics_by_window_4h.csv").rename(
        columns={"test_RMSE": "rmse_mean"})
    linear = linear[linear.model.isin(["LinearRegression", "ElasticNet"])]
    rmse = pd.concat([seed_models[seed_models.window.eq(window)], tft[tft.window.eq(window)], linear])
    rmse = rmse[["model", "feature_block", "rmse_mean"]].drop_duplicates(["model", "feature_block"])
    return rmse.set_index(["model", "feature_block"])["rmse_mean"]


def benchmarks(window, origins):
    """Squared errors of the zero-change and seasonal naive forecasts at every test origin."""
    tabular = pd.read_csv(C.CODES / f"04_Model_Inputs/{window}/tabular_test.csv", low_memory=False)
    tabular["hive_id"] = tabular["hive_id"].astype("string").str.strip().astype(str)
    tabular["ts_hour"] = pd.to_datetime(tabular["ts_hour"])
    merged = origins.merge(tabular[KEYS + [C.cfg.TARGET_COL, "target_same_hour_l1d"]],
                           on=KEYS, how="left", validate="one_to_one")
    target = merged[C.cfg.TARGET_COL]
    assert target.notna().all() and np.allclose(target, merged.y_true, atol=1e-6)

    forecasts = (("Naive (zero)", np.zeros(len(merged))),
                 ("Seasonal naive", merged["target_same_hour_l1d"].to_numpy(float)))
    losses = []
    for name, prediction in forecasts:
        assert np.isfinite(prediction).all(), name
        losses.append(merged[KEYS + ["date", "hour"]].assign(
            model=name, feature_block="BENCHMARK", squared_error=(merged.y_true - prediction) ** 2))
    return pd.concat(losses)


def score_foundation_models(window, tsfm, origins, total_sum_squares, summary):
    """Accuracy of each foundation model and context; returns their origin-level losses."""
    origin_keys = set(zip(origins.hive_id, origins.ts_hour))
    losses = []
    for (model, context), group in tsfm.groupby(["model", "context"]):
        assert set(zip(group.hive_id, group.ts_hour)) == origin_keys, (window, model, context)
        for point, column in (("mean", "y_pred"), ("median path", "y_pred_median_path")):
            squared_error = (group.y_true - group[column]) ** 2
            label = f"{model} {context}" + ("" if point == "mean" else " (median)")
            losses.append(group[KEYS + ["date", "hour"]].assign(
                model=label, feature_block="TSFM", squared_error=squared_error.to_numpy()))
            summary.append({
                "window": window, "model": model, "context": context, "point": point,
                "rmse": float(np.sqrt(squared_error.mean())),
                "mae": float(np.abs(group.y_true - group[column]).mean()),
                "r2": float(1 - squared_error.sum() / total_sum_squares),
                "n": len(group),
                "median_n_context": float(group.n_context.median()),
            })
    return pd.concat(losses)


def loss_matrix(*loss_panels):
    """Mean squared error across hives for each date and origin hour, one column per forecast."""
    panel = pd.concat(loss_panels, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel["hour"] = pd.to_numeric(panel["hour"]).astype(int)
    aggregated = aggregate_losses(panel)
    aggregated["name"] = aggregated.model + " | " + aggregated.feature_block
    wide = aggregated.pivot_table(index=["date", "hour"], columns="name",
                                  values="squared_error", aggfunc="first")
    missing = wide.isna().sum()
    assert wide.notna().all().all(), missing[missing > 0]
    return wide.sort_index()


def rmse_of(losses, model):
    return float(np.sqrt(losses[losses.model.eq(model)].squared_error.mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    args = parser.parse_args()
    pred_dir = Path(args.pred_dir)
    summary, dm_rows, weather_rows = [], [], []

    for window in WINDOWS:
        prediction_file = pred_dir / f"tsfm_predictions_{window}.csv"
        if not prediction_file.exists():
            continue
        origins, _ = C.test_origins(window)
        origins["hive_id"] = origins.hive_id.astype(str)
        origins["ts_hour"] = pd.to_datetime(origins.ts_hour)
        total_sum_squares = ((origins.y_true - origins.y_true.mean()) ** 2).sum()

        paper_losses = load_model_predictions(C.CODES, window)
        paper_losses["hive_id"] = paper_losses.hive_id.astype(str)
        paper_losses["ts_hour"] = pd.to_datetime(paper_losses.ts_hour)
        benchmark_losses = benchmarks(window, origins)

        files = [prediction_file, pred_dir / f"tsfm_cov_predictions_{window}.csv"]
        tsfm = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
        tsfm["hive_id"] = tsfm.hive_id.astype(str)
        tsfm["ts_hour"] = pd.to_datetime(tsfm.ts_hour)
        tsfm["date"] = pd.to_datetime(tsfm.date)
        tsfm_losses = score_foundation_models(window, tsfm, origins, total_sum_squares, summary)

        # Reference rows: the saved Table 8 RMSE and the two benchmarks.
        for (model, block), rmse in table8_rmse(window).items():
            summary.append({"window": window, "model": model, "context": block, "point": "Table 8",
                            "rmse": float(rmse), "n": len(origins)})
        for (name, block), group in benchmark_losses.groupby(["model", "feature_block"]):
            summary.append({"window": window, "model": name, "context": block, "point": "benchmark",
                            "rmse": float(np.sqrt(group.squared_error.mean())),
                            "r2": float(1 - group.squared_error.sum() / total_sum_squares),
                            "n": len(group)})

        wide = loss_matrix(paper_losses, benchmark_losses, tsfm_losses)
        print(f"{window}: {len(wide)} date-hour loss observations, {wide.shape[1]} forecasts")

        # Every foundation model against every paper model and benchmark.
        tsfm_columns = [c for c in wide.columns if c.endswith(TSFM_SUFFIX)]
        other_columns = [c for c in wide.columns if not c.endswith(TSFM_SUFFIX)]
        for tsfm_column in tsfm_columns:
            for other_column in other_columns:
                result = dm_test(wide[tsfm_column], wide[other_column])
                dm_rows.append({"window": window, "tsfm": tsfm_column.replace(TSFM_SUFFIX, ""),
                                "against": other_column, **result})

        # Nested weather test for Chronos-2: dm_test(H, HW), a positive statistic favours HW.
        for context in ["ctx25", "ctx52", "ctx512"]:
            hour_only = f"Chronos-2 +hour {context}"
            with_weather = f"Chronos-2 +hour+weather {context}"
            if hour_only + TSFM_SUFFIX in wide and with_weather + TSFM_SUFFIX in wide:
                result = dm_test(wide[hour_only + TSFM_SUFFIX], wide[with_weather + TSFM_SUFFIX])
                weather_rows.append({"window": window, "context": context,
                                     "rmse_H": rmse_of(tsfm_losses, hour_only),
                                     "rmse_HW": rmse_of(tsfm_losses, with_weather), **result})

    out = pred_dir / "evaluation"
    out.mkdir(exist_ok=True)
    pd.DataFrame(summary).to_csv(out / "accuracy_summary.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(out / "dm_tsfm_vs_models.csv", index=False)
    pd.DataFrame(weather_rows).to_csv(out / "dm_chronos2_weather.csv", index=False)
    print(pd.DataFrame(weather_rows).round(4).to_string(index=False))

    summary = pd.DataFrame(summary)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        for window, group in summary.groupby("window", sort=False):
            print(f"\n===== {window}")
            print(group.drop(columns="window").sort_values("rmse").round(4).to_string(index=False))
        dms = pd.DataFrame(dm_rows)
        key = dms[dms.tsfm.str.contains("ctx25|ctx512") & ~dms.tsfm.str.contains("median")]
        key = key[key.against.str.contains("TransformerEncoder|XGBoost|Seasonal|Naive")]
        columns = ["window", "tsfm", "against", "mean_loss_diff_a_minus_b", "dm_stat", "p_value_two_sided"]
        print(key[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
