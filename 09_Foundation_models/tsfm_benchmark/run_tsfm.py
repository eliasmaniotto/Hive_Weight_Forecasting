"""Zero-shot forecasts of the four-hour weight change by three time series foundation models.

Each model receives only the hourly weight changes of the hive up to the origin t, forecasts
the next four hourly changes, and the forecast of the target is their sum. Nothing is
trained or tuned. The models are loaded with the tsfmvol wrappers and their settings
(src/tsfmvol/models/foundation.py), with three changes for these data. TTM receives the
hourly frequency token (7) in place of the daily one (8). TimesFM runs with
infer_is_positive=False, because weight changes are signed. Chronos-Bolt returns its median
as "mean", so the mean is the average of its nine quantiles (0.1 to 0.9), and the median
path is kept as a sensitivity column.

Context variants:
  ctx25   the 25 hourly changes t-24..t that our sequential models receive (same information);
  ctx52   the last 52 clean hourly changes (TTM's shortest pretrained context);
  ctx512  up to 512 clean hourly changes, which is more history than our models receive.
A clean context is the longest run of consecutive observed hours that ends at t.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as C

# tsfmvol is the wrapper package for the foundation models.
# Set TSFMVOL_SRC to its src folder, or install it, before running.
if os.environ.get("TSFMVOL_SRC"):
    sys.path.insert(0, os.environ["TSFMVOL_SRC"])
from tsfmvol.models.foundation import ChronosModel, TimesFMModel  # noqa: E402

HORIZON = 4
TTM_LENGTHS = (52, 90, 180, 360, 512)
HOURLY_TOKEN = 7


def contexts_for(window):
    rows, ctx25 = C.test_origins(window)
    idx = C.series_index(C.long_history(window))
    long = [C.clean_context(idx, h, ts) for h, ts in zip(rows.hive_id, rows.ts_hour)]
    for i, c in enumerate(long):  # the 25-hour input must be the tail of the clean context
        assert len(c) >= 25 and np.allclose(c[-25:], ctx25[i], atol=1e-5)
    return rows, {
        "ctx25": [ctx25[i] for i in range(len(rows))],
        "ctx52": [c[-52:] for c in long],
        "ctx512": [c[-512:] for c in long],
    }


def run_chronos(ctxs, batch=256):
    # Same model and settings as tsfmvol's ChronosModel.load_model (bfloat16 on GPU). The keyword
    # is torch_dtype because transformers 4.52.1, tsfmvol's pinned version, predates the dtype alias.
    from chronos.chronos_bolt import ChronosBoltPipeline
    m = ChronosModel("amazon/chronos-bolt-base", device="cuda")
    m.pipeline = ChronosBoltPipeline.from_pretrained(m.model_id, device_map="cuda", torch_dtype=torch.bfloat16)
    mean, med = [], []
    for s in range(0, len(ctxs), batch):
        part = [torch.tensor(c, dtype=torch.float32) for c in ctxs[s:s + batch]]
        levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        q, _ = m.pipeline.predict_quantiles(part, prediction_length=HORIZON, quantile_levels=levels)
        q = q.float().cpu().numpy()
        mean.append(q.mean(axis=2))
        med.append(q[:, :, 4])
    return np.concatenate(mean), np.concatenate(med)


_TIMESFM = None


def run_timesfm(ctxs, batch=256):
    global _TIMESFM
    if _TIMESFM is None:
        _TIMESFM = TimesFMModel(context_length=C.MAX_CONTEXT, device="cuda")
        _TIMESFM.load_model()
        import timesfm
        _TIMESFM.model.compile(timesfm.ForecastConfig(
            max_context=C.MAX_CONTEXT, max_horizon=256, normalize_inputs=True,
            use_continuous_quantile_head=True, force_flip_invariance=True,
            infer_is_positive=False, fix_quantile_crossing=True))
    mean, med = [], []
    for s in range(0, len(ctxs), batch):
        point, quant = _TIMESFM.model.forecast(horizon=HORIZON, inputs=[np.asarray(c, dtype=np.float64) for c in ctxs[s:s + batch]])
        mean.append(np.asarray(quant)[:, :HORIZON, 0])  # index 0 is the mean
        med.append(np.asarray(point)[:, :HORIZON])
    return np.concatenate(mean), np.concatenate(med)


_TTM = {}


def ttm_model(length):
    if length not in _TTM:
        from tsfm_public import get_model
        pred_len = {512: 96, 360: 60, 180: 60, 90: 30, 52: 16}[length]
        model = get_model(model_path="ibm-granite/granite-timeseries-ttm-r2",
                          context_length=length, prediction_length=pred_len, freq="h")
        print(f"TTM length {length}: branch context {model.config.context_length}, "
              f"frequency prefix {getattr(model.config, 'resolution_prefix_tuning', None)}", flush=True)
        _TTM[length] = model.cuda().eval()
    return _TTM[length]


def run_ttm(ctxs, batch=512):
    """TTM needs a fixed pretrained context length: each origin uses the longest one it fills.

    An origin with fewer than 52 clean hours is left-padded to 52 with zeros, and the padded
    hours are marked unobserved through past_observed_mask.
    """
    lengths = np.array([max([L for L in TTM_LENGTHS if L <= len(c)], default=52) for c in ctxs])
    out = np.full((len(ctxs), HORIZON), np.nan)
    used = np.zeros(len(ctxs), dtype=int)
    for L in sorted(set(lengths)):
        sel = np.flatnonzero(lengths == L)
        model = ttm_model(L)
        for s in range(0, len(sel), batch):
            ii = sel[s:s + batch]
            vals = np.zeros((len(ii), L), dtype=np.float32)
            mask = np.zeros((len(ii), L), dtype=bool)
            for r, i in enumerate(ii):
                c = ctxs[i][-L:]
                vals[r, L - len(c):] = c
                mask[r, L - len(c):] = True
            x = torch.tensor(vals).unsqueeze(-1).cuda()
            msk = torch.tensor(mask).unsqueeze(-1).cuda()
            tok = torch.full((len(ii),), HOURLY_TOKEN, dtype=torch.long).cuda()
            with torch.no_grad():
                y = model(past_values=x, past_observed_mask=msk, freq_token=tok).prediction_outputs[:, :HORIZON, 0]
            out[ii] = y.cpu().numpy()
            used[ii] = np.minimum(mask.sum(axis=1), L)
    return out, out.copy(), used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", nargs="+", default=["early", "mid", "late"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N origins only (smoke test)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    for w in args.windows:
        rows, ctx = contexts_for(w)
        if args.limit:
            rows = rows.iloc[:args.limit].copy()
            ctx = {k: v[:args.limit] for k, v in ctx.items()}
        frames = []
        jobs = [("Chronos-Bolt-base", run_chronos, ["ctx25", "ctx52", "ctx512"]),
                ("TimesFM-2.5", run_timesfm, ["ctx25", "ctx52", "ctx512"]),
                ("TTM-r2", run_ttm, ["ctx52", "ctx512"])]
        for name, fn, variants in jobs:
            for v in variants:
                t0 = time.time()
                res = fn(ctx[v])
                mean, med = res[0], res[1]
                df = rows.copy()
                df["window"], df["model"], df["context"] = w, name, v
                df["n_context"] = res[2] if len(res) > 2 else [len(c) for c in ctx[v]]
                df["y_pred"] = mean.sum(axis=1)
                df["y_pred_median_path"] = med.sum(axis=1)
                df["squared_error"] = (df.y_true - df.y_pred) ** 2
                assert np.isfinite(df.y_pred).all(), (w, name, v)
                rmse = float(np.sqrt(df.squared_error.mean()))
                print(f"{w:5s} {name:18s} {v:6s} n={len(df)} RMSE={rmse:.4f} ({time.time()-t0:.1f}s)", flush=True)
                frames.append(df)
        pd.concat(frames).to_csv(out / f"tsfm_predictions_{w}.csv", index=False)


if __name__ == "__main__":
    main()
