"""Numbers for the paper's foundation-model table.

For each window, foundation model and context: test RMSE and R2, the DM test against the
window leader, and membership in the 90% model confidence sets. Then the Chronos-2 weather
comparison: Delta MSE (%) of adding weather to the hour-of-day model, as in Equation
(weather_mse_reduction), on origin-level losses averaged as in Equation (loss).

Run from this folder, after run_tsfm.py, run_tsfm_cov.py, evaluate.py and mcs_with_tsfm.py:
    python table_numbers.py <prediction folder>
The prediction folder defaults to tsfm_benchmark/outputs (the paper run was
outputs/full_20261019_144629 on the Duke cluster). Writes evaluation/paper_table_numbers.csv.
"""
import sys
from pathlib import Path

import pandas as pd

import common  # noqa: F401  (puts 06_Models and 07_Statistical_Tests on the import path)
from statistical_loss_inputs import aggregate_losses

PRED_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "outputs"
EVALUATION = PRED_DIR / "evaluation"
WINDOWS = ["early", "mid", "late"]

# Most accurate paper model in each window (model | information set).
LEADER = {
    "early": "TransformerEncoder | HIVE_PLUS_WEATHER",
    "mid": "TransformerEncoder | HIVE_CORE",
    "late": "XGBoost | HIVE_PLUS_WEATHER",
}
TABLE_MODELS = [
    "Chronos-Bolt-base", "Chronos-2", "TimesFM-2.5", "TTM-r2",
    "Chronos-2 +hour", "TimesFM-2.5 +hour", "Chronos-2 +hour+weather",
]


def contexts_of(model):
    """TTM has no 25-hour model, so its short context is 52 hours."""
    return (["ctx52"] if model == "TTM-r2" else ["ctx25"]) + ["ctx512"]


def mcs_sets_containing(label, window, mcs):
    """Names of the 90% confidence sets (with foundation models) that contain this forecast."""
    sets = mcs[(mcs.run_label == window) & (mcs.confidence_level == 0.9)
               & mcs.feature_block.str.contains("TSFM")]
    return [name for name, members in zip(sets.feature_block, sets.mcs_models)
            if label in [member.strip() for member in members.split(",")]]


def table_rows(accuracy, dm, mcs):
    rows = []
    for window in WINDOWS:
        for model in TABLE_MODELS:
            for context in contexts_of(model):
                score = accuracy[(accuracy.window == window) & (accuracy.model == model)
                                 & (accuracy.context == context)]
                if score.empty:
                    continue
                label = f"{model} {context}"
                vs_leader = dm[(dm.window == window) & (dm.tsfm == label)
                               & (dm.against == LEADER[window])].iloc[0]
                rows.append({
                    "window": window, "model": model, "context": context,
                    "rmse": score.rmse.iloc[0], "r2": score.r2.iloc[0],
                    "dm_vs_leader": vs_leader.dm_stat,
                    "p_vs_leader": vs_leader.p_value_two_sided,
                    "in_90_mcs": "; ".join(mcs_sets_containing(label, window, mcs)),
                })
    return pd.DataFrame(rows)


def print_weather_gain():
    """Delta MSE (%) of Chronos-2 with weather against Chronos-2 with hour of day only."""
    columns = ["model", "feature_block", "hive_id", "ts_hour", "date", "hour", "squared_error"]
    for window in WINDOWS:
        tsfm = pd.read_csv(PRED_DIR / f"tsfm_cov_predictions_{window}.csv")
        tsfm["model"] = tsfm.model + " " + tsfm.context
        tsfm["feature_block"] = "TSFM"
        tsfm["date"] = pd.to_datetime(tsfm.date)
        losses = aggregate_losses(tsfm[columns])
        for context in ["ctx25", "ctx52", "ctx512"]:
            mse_hour = losses[losses.model.eq(f"Chronos-2 +hour {context}")].squared_error.mean()
            mse_weather = losses[losses.model.eq(f"Chronos-2 +hour+weather {context}")].squared_error.mean()
            print(window, context, "Delta MSE (%) =", round(100 * (mse_hour - mse_weather) / mse_hour, 2))


def main():
    accuracy = pd.read_csv(EVALUATION / "accuracy_summary.csv")
    accuracy = accuracy[accuracy.point.eq("mean")]
    dm = pd.read_csv(EVALUATION / "dm_tsfm_vs_models.csv")
    mcs = pd.read_csv(EVALUATION / "mcs_with_tsfm_summary.csv")

    table = table_rows(accuracy, dm, mcs)
    table.to_csv(EVALUATION / "paper_table_numbers.csv", index=False)
    with pd.option_context("display.width", 250):
        print(table.round(4).to_string(index=False))
    print_weather_gain()


if __name__ == "__main__":
    main()
