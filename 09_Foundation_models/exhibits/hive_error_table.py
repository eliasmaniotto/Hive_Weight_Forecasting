"""Appendix table of hive-level RMSE for every model, built from the saved outputs of 07_Statistical_Tests.

For each window, model and information set: the first quartile, median and third quartile of the
hive-level test RMSE (per-seed RMSE averaged over the ten seeds, as in the appendix figures), and
the number of test hives on which the model has a lower RMSE than the seasonal naive forecast
y_hat = y_{t-24}. The seasonal naive forecast comes from 04_Model_Inputs/<window>/tabular_test.csv,
aligned on the test rows of Linear Regression as in 04_Export_Manuscript_Tables.py.

Checks before writing: the quartiles reproduce hive_error_summary.csv, and the counts for the
window leaders reproduce the counts stated in Subsection 6.3 of the paper.
"""
from pathlib import Path

import numpy as np
import pandas as pd

CODES = Path(__file__).resolve().parents[2]  # the Codes folder
APPX = CODES / "07_Statistical_Tests/forecast_error_analysis/appendix_by_window"
OUT = Path(__file__).resolve().parent / "output"
TARGET = "y_delta_w_sum_h4_central_9_15_until19"
WINDOWS = ["early", "mid", "late"]
BLOCKS = ["HIVE_CORE", "HIVE_PLUS_WEATHER"]
MODELS = {"LinearRegression": "Linear Regression", "ElasticNet": "Elastic Net", "RandomForest": "RF",
          "XGBoost": "XGBoost", "FNN": "FNN", "LSTM": "LSTM", "TransformerEncoder": "TE", "TemporalFusionTransformer": "TFT"}
# Counts stated in Subsection 6.3 for the window leader: (window, model) -> (H, HW)
TEXT_COUNTS = {("early", "TransformerEncoder"): (34, 34), ("mid", "TransformerEncoder"): (36, 32),
               ("late", "XGBoost"): (33, 31)}


def seasonal_naive_by_hive(window):
    inputs = pd.read_csv(CODES / "04_Model_Inputs" / window / "tabular_test.csv", low_memory=False)
    pred = pd.read_csv(CODES / "06_Models/results/tabular" / f"run_{window}" / "tabular_test_predictions_4h.csv",
                       low_memory=False)
    pred = pred[pred.model.eq("LinearRegression") & pred.feature_block.eq("HIVE_CORE")][["hive_id", "ts_hour", "y_true"]]
    for f in (inputs, pred):
        f["hive_id"] = f.hive_id.astype("string").str.strip()
        f["ts_hour"] = pd.to_datetime(f.ts_hour)
    a = pred.merge(inputs[["hive_id", "ts_hour", TARGET, "target_same_hour_l1d"]], on=["hive_id", "ts_hour"],
                   how="inner", validate="one_to_one")
    assert len(a) == len(pred) and not a.isna().any().any(), window
    assert np.allclose(a.y_true, a[TARGET], atol=1e-10, rtol=0), window
    a["se"] = (a.y_true - a.target_same_hour_l1d) ** 2
    return a.groupby("hive_id").se.mean().pow(0.5).rename("rmse_sn")


def main():
    hm = pd.read_csv(APPX / "hive_metrics.csv", float_precision="round_trip")
    hm["hive_id"] = hm.hive_id.astype("string").str.strip()
    ref = pd.read_csv(APPX / "hive_error_summary.csv", float_precision="round_trip")
    rows = []
    for w in WINDOWS:
        sn = seasonal_naive_by_hive(w)
        n = sn.size
        for m in MODELS:
            for b in BLOCKS:
                part = hm[hm.window.eq(w) & hm.model.eq(m) & hm.feature_block.eq(b)].set_index("hive_id")
                assert part.index.is_unique and set(part.index) == set(sn.index), (w, m, b)
                q1, med, q3 = np.percentile(part.rmse_mean, [25, 50, 75])
                r = ref[ref.window.eq(w) & ref.model.eq(m) & ref.feature_block.eq(b)].iloc[0]
                assert np.allclose([q1, med, q3], [r.rmse_p25, r.rmse_median, r.rmse_p75], atol=1e-12), (w, m, b)
                beats = int((part.rmse_mean < sn.loc[part.index]).sum())
                rows.append(dict(window=w, model=m, block=b, n=n, q1=q1, median=med, q3=q3, beats=beats))
        q1, med, q3 = np.percentile(sn, [25, 50, 75])
        for b in BLOCKS:
            rows.append(dict(window=w, model="SN", block=b, n=n, q1=q1, median=med, q3=q3, beats=np.nan))
    t = pd.DataFrame(rows)
    for (w, m), (h, hw) in TEXT_COUNTS.items():
        got = t[t.window.eq(w) & t.model.eq(m)].set_index("block").beats
        assert (got["HIVE_CORE"], got["HIVE_PLUS_WEATHER"]) == (h, hw), (w, m, got.to_dict())
    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT / "hive_error_table.csv", index=False)

    lines = []
    for w in WINDOWS:
        n = int(t[t.window.eq(w)].n.iloc[0])
        lines.append(rf"\midrule" if lines else "")
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{w.capitalize()} window, {n} test hives}}}} \\")
        lines.append(r"\addlinespace[2pt]")
        for m, label in [("SN", "Seasonal naive")] + list(MODELS.items()):
            cells = []
            for b in BLOCKS:
                r = t[t.window.eq(w) & t.model.eq(m) & t.block.eq(b)].iloc[0]
                beats = "---" if m == "SN" else f"{int(r.beats)}"
                cells += [f"{r.q1:.3f}", f"{r['median']:.3f}", f"{r.q3:.3f}", beats]
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    (OUT / "hive_error_table_rows.tex").write_text("\n".join(l for l in lines if l) + "\n")
    print(t.pivot_table(index=["window", "model"], columns="block", values="beats").to_string())
    print("Quartiles match the saved summary and leader counts match Subsection 6.3.")


if __name__ == "__main__":
    main()
