"""Model Confidence Set with the zero-shot foundation models added, using the MCS code of 07_Statistical_Tests unchanged.

Comparison sets per window (90 and 75 percent, 5,000 circular block bootstrap draws, block 7, seed 42):
  H                 our eight models under H, as in the paper (reproduction check);
  H + TSFM 25h      plus the foundation models with the 25-hour context: Chronos-Bolt and TimesFM on the
                    weight history alone, and Chronos-2 and TimesFM with hour of day;
  H + TSFM 512h     our eight H models plus the univariate and hour-of-day variants with up to 512 hours;
  HW + TSFM 25h     our eight HW models plus every 25-hour variant, Chronos-2 with weather included;
  HW + TSFM 512h    our eight HW models plus every 512-hour variant, Chronos-2 with weather included.
The H set must reproduce the saved MCS exactly before the other sets are read.
"""
import argparse
import importlib.util
from pathlib import Path

import pandas as pd

import common as C
from statistical_loss_inputs import aggregate_losses, load_model_predictions

spec = importlib.util.spec_from_file_location("mcs", C.CODES / "07_Statistical_Tests/02_Model_Confidence_Set.py")
mcs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mcs)

SETS = {
    "H": ("HIVE_CORE", []),
    "HW": ("HIVE_PLUS_WEATHER", []),
    "H + TSFM 25h": ("HIVE_CORE", ["Chronos-Bolt-base ctx25", "TimesFM-2.5 ctx25", "Chronos-2 ctx25",
                                   "Chronos-2 +hour ctx25", "TimesFM-2.5 +hour ctx25"]),
    "H + TSFM 512h": ("HIVE_CORE", ["Chronos-Bolt-base ctx512", "TimesFM-2.5 ctx512", "TTM-r2 ctx512", "Chronos-2 ctx512",
                                    "Chronos-2 +hour ctx512", "TimesFM-2.5 +hour ctx512"]),
    "HW + TSFM 25h": ("HIVE_PLUS_WEATHER", ["Chronos-Bolt-base ctx25", "TimesFM-2.5 ctx25", "Chronos-2 ctx25",
                                            "Chronos-2 +hour ctx25", "TimesFM-2.5 +hour ctx25",
                                            "Chronos-2 +hour+weather ctx25"]),
    "HW + TSFM 512h": ("HIVE_PLUS_WEATHER", ["Chronos-Bolt-base ctx512", "TimesFM-2.5 ctx512", "TTM-r2 ctx512", "Chronos-2 ctx512",
                                             "Chronos-2 +hour ctx512", "TimesFM-2.5 +hour ctx512",
                                             "Chronos-2 +hour+weather ctx512"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    args = ap.parse_args()
    pred_dir = Path(args.pred_dir)
    ref = pd.read_csv(C.CODES.parent / "reference_08/model_confidence_set_results/combined_separate_windows/model_confidence_set_summary.csv")
    out_rows, paths = [], []
    for w in ["early", "mid", "late"]:
        ours = load_model_predictions(C.CODES, w)
        ours["hive_id"] = ours.hive_id.astype(str)
        ours["ts_hour"] = pd.to_datetime(ours.ts_hour)
        fm = pd.concat([pd.read_csv(pred_dir / f"tsfm_predictions_{w}.csv"),
                        pd.read_csv(pred_dir / f"tsfm_cov_predictions_{w}.csv")], ignore_index=True)
        fm["hive_id"] = fm.hive_id.astype(str)
        fm["ts_hour"] = pd.to_datetime(fm.ts_hour)
        fm["model"] = fm.model + " " + fm.context
        frames = []
        for name, (block, extra) in SETS.items():
            a = ours[ours.feature_block.eq(block)].assign(feature_block=name)
            b = fm[fm.model.isin(extra)][["model", "hive_id", "ts_hour", "date", "hour", "squared_error"]].assign(feature_block=name)
            assert b.model.nunique() == len(extra), (w, name)
            frames += [a[b.columns.tolist()], b]
        panel = pd.concat(frames, ignore_index=True)
        panel["date"] = pd.to_datetime(panel["date"])
        panel["hour"] = pd.to_numeric(panel["hour"]).astype(int)
        mcs.FEATURE_BLOCKS = list(SETS)
        summary, path = mcs.model_confidence_sets(aggregate_losses(panel), w)
        out_rows.append(summary)
        paths.append(path)
        # reproduction check on the plain H set
        for mine_name, ref_name in (("H", "HIVE_CORE"), ("HW", "HIVE_PLUS_WEATHER")):
            mine = summary[summary.feature_block.eq(mine_name)].set_index("confidence_level")
            theirs = ref[ref.run_label.eq(w) & ref.feature_block.eq(ref_name)].set_index("confidence_level")
            for cl in mine.index:
                assert mine.loc[cl, "mcs_models"] == theirs.loc[cl, "mcs_models"], (w, mine_name, cl)
                assert int(mine.loc[cl, "n_obs"]) == int(theirs.loc[cl, "n_obs"])
        print(f"{w}: plain H and HW sets reproduce the saved MCS at both levels")
    s = pd.concat(out_rows, ignore_index=True)
    out = pred_dir / "evaluation"
    out.mkdir(exist_ok=True)
    s.to_csv(out / "mcs_with_tsfm_summary.csv", index=False)
    pd.concat(paths, ignore_index=True).to_csv(out / "mcs_with_tsfm_paths.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 200):
        print(s[["run_label", "feature_block", "confidence_level", "n_obs", "best_model_by_mean_loss", "mcs_models"]].to_string(index=False))


if __name__ == "__main__":
    main()
