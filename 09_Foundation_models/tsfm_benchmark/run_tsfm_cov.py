"""Zero-shot foundation models that take covariates: Chronos-2 and TimesFM 2.5 with in-context regression.

Every variant uses the same clean context as run_tsfm.py (the longest run of consecutive observed
hours ending at t, cut to 25, 52 or 512 hours), so the variants differ only in what enters:

  Chronos-2                  the hourly weight changes alone;
  Chronos-2 +hour            plus hour of day (sin, cos) over the context and as a known future
                             input over t+1..t+4, which is the information set H without coordinates;
  Chronos-2 +hour+weather    plus the five ERA5 variables over the context only, observed up to t,
                             which is HW without coordinates;
  TimesFM-2.5 +hour          TimesFM with hour of day through its in-context linear regression
                             ("xreg + timesfm"), which needs covariates over the horizon too.

The coordinates are constant within a series, so a model that forecasts each series on its own
cannot use them, and they are left out. No future weather enters any variant. The mean forecast
is the average of the nine deciles for Chronos-2 and the mean head for TimesFM, as in run_tsfm.py.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as C

HORIZON = 4
WEATHER = ["temp_c", "rain_mm", "solar_wm2", "dewpoint_c", "surface_pressure_hpa"]
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def hour_terms(times):
    h = pd.DatetimeIndex(times).hour.to_numpy()
    return np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)


def build(window):
    rows, ctx25 = C.test_origins(window)
    frames = C.load_window(window)
    cols = [C.cfg.HIVE_COL, C.cfg.TIME_COL, "delta_w", "hour_sin", "hour_cos"] + WEATHER
    panel = pd.concat([f[cols] for f in frames], ignore_index=True)
    for c in cols[2:]:
        panel[c] = pd.to_numeric(panel[c], errors="coerce")
    panel = panel.drop_duplicates([C.cfg.HIVE_COL, C.cfg.TIME_COL]).sort_values([C.cfg.HIVE_COL, C.cfg.TIME_COL])
    by_hive = {h: g.reset_index(drop=True) for h, g in panel.groupby(C.cfg.HIVE_COL, sort=False)}
    idx = C.series_index(panel)
    items = []
    for i, (h, ts) in enumerate(zip(rows.hive_id, rows.ts_hour)):
        c = C.clean_context(idx, h, ts)
        assert np.allclose(c[-25:], ctx25[i], atol=1e-5)
        g = by_hive[h]
        end = int(np.searchsorted(g[C.cfg.TIME_COL].to_numpy(dtype="datetime64[ns]"), np.datetime64(ts), side="right"))
        seg = g.iloc[end - len(c):end]
        assert np.allclose(seg["delta_w"].to_numpy(), c) and seg[C.cfg.TIME_COL].iloc[-1] == ts
        # the stored hour terms must equal the ones we compute for the future steps
        s_, c_ = hour_terms(seg[C.cfg.TIME_COL])
        assert np.allclose(s_, seg["hour_sin"]) and np.allclose(c_, seg["hour_cos"])
        fut = pd.date_range(ts + pd.Timedelta(hours=1), periods=HORIZON, freq="h")
        fs, fc = hour_terms(fut)
        items.append({"y": c, "hs": s_, "hc": c_, "fs": fs, "fc": fc,
                      "wx": {v: seg[v].to_numpy(float) for v in WEATHER}})
    return rows, items


def cut(items, L):
    out = []
    for it in items:
        k = min(L, len(it["y"]))
        out.append({"y": it["y"][-k:], "hs": it["hs"][-k:], "hc": it["hc"][-k:], "fs": it["fs"], "fc": it["fc"],
                    "wx": {v: a[-k:] for v, a in it["wx"].items()}})
    return out


_C2 = None


def chronos2(items, mode, batch=256):
    global _C2
    if _C2 is None:
        from chronos import Chronos2Pipeline
        _C2 = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda", torch_dtype=torch.bfloat16)
    inputs = []
    for it in items:
        d = {"target": torch.tensor(it["y"], dtype=torch.float32)}
        if mode in ("hour", "hour+weather"):
            past = {"hour_sin": torch.tensor(it["hs"], dtype=torch.float32), "hour_cos": torch.tensor(it["hc"], dtype=torch.float32)}
            if mode == "hour+weather":
                past.update({v: torch.tensor(a, dtype=torch.float32) for v, a in it["wx"].items()})
            d["past_covariates"] = past
            d["future_covariates"] = {"hour_sin": torch.tensor(it["fs"], dtype=torch.float32), "hour_cos": torch.tensor(it["fc"], dtype=torch.float32)}
        inputs.append(d)
    q, _ = _C2.predict_quantiles(inputs, prediction_length=HORIZON, quantile_levels=LEVELS, batch_size=batch)
    q = np.stack([x.float().cpu().numpy()[0] for x in q])  # (n, horizon, 9)
    return q.mean(axis=2), q[:, :, 4]


_TFM = None


def timesfm_hour(items, batch=256):
    global _TFM
    if _TFM is None:
        import sys
        import os
        if os.environ.get("TSFMVOL_SRC"):  # tsfmvol source folder, as in run_tsfm.py
            sys.path.insert(0, os.environ["TSFMVOL_SRC"])
        import timesfm
        from tsfmvol.models.foundation import TimesFMModel
        m = TimesFMModel(context_length=C.MAX_CONTEXT, device="cuda")
        m.load_model()
        m.model.compile(timesfm.ForecastConfig(
            max_context=C.MAX_CONTEXT, max_horizon=256, normalize_inputs=True,
            use_continuous_quantile_head=True, force_flip_invariance=True,
            infer_is_positive=False, fix_quantile_crossing=True, return_backcast=True))
        _TFM = m.model
    mean, med = [], []
    for s in range(0, len(items), batch):
        part = items[s:s + batch]
        point, quant = _TFM.forecast_with_covariates(
            inputs=[it["y"].astype(np.float64) for it in part],
            dynamic_numerical_covariates={
                "hour_sin": [np.concatenate([it["hs"], it["fs"]]) for it in part],
                "hour_cos": [np.concatenate([it["hc"], it["fc"]]) for it in part]},
            xreg_mode="xreg + timesfm", force_on_cpu=True)
        mean.append(np.stack([np.asarray(x)[:HORIZON, 0] for x in quant]))
        med.append(np.stack([np.asarray(x)[:HORIZON] for x in point]))
    return np.concatenate(mean), np.concatenate(med)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", nargs="+", default=["early", "mid", "late"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    for w in args.windows:
        rows, items = build(w)
        if args.limit:
            rows, items = rows.iloc[:args.limit].copy(), items[:args.limit]
        nonfinite = sum(int(sum((~np.isfinite(a)).sum() for a in it["wx"].values())) for it in items)
        print(f"{w}: {len(items)} origins, non-finite weather values in the 512-hour contexts: {nonfinite}", flush=True)
        frames = []
        jobs = [("Chronos-2", lambda x: chronos2(x, "none")),
                ("Chronos-2 +hour", lambda x: chronos2(x, "hour")),
                ("Chronos-2 +hour+weather", lambda x: chronos2(x, "hour+weather")),
                ("TimesFM-2.5 +hour", timesfm_hour)]
        for L, tag in ((25, "ctx25"), (52, "ctx52"), (512, "ctx512")):
            sub = cut(items, L)
            for name, fn in jobs:
                t0 = time.time()
                mean, med = fn(sub)
                df = rows.copy()
                df["window"], df["model"], df["context"] = w, name, tag
                df["n_context"] = [len(it["y"]) for it in sub]
                df["y_pred"] = mean.sum(axis=1)
                df["y_pred_median_path"] = med.sum(axis=1)
                df["squared_error"] = (df.y_true - df.y_pred) ** 2
                assert np.isfinite(df.y_pred).all(), (w, name, tag)
                print(f"{w:5s} {name:24s} {tag:6s} n={len(df)} RMSE={np.sqrt(df.squared_error.mean()):.4f} ({time.time()-t0:.1f}s)", flush=True)
                frames.append(df)
        pd.concat(frames).to_csv(out / f"tsfm_cov_predictions_{w}.csv", index=False)


if __name__ == "__main__":
    main()
