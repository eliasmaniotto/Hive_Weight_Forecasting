"""Print input definitions, sample splits and saved collinearity diagnostics.

Templates contain scientific definitions, not estimated results. Numerical
tables read saved data and are validated before any output is written.
Run directly, or through this folder's print_tables.py. No model is trained.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Path(__file__).resolve().parent / "table_templates"
WINDOWS = ("early", "mid", "late")
BLOCKS = ("HIVE_CORE", "HIVE_PLUS_WEATHER")
ROW = r" \\"
FEATURE_GROUPS = {
    "TABULAR_HIVE": "delta_w delta_w_l1 delta_w_l2 delta_w_l3 delta_w_l24 "
        "target_same_hour_l1d recent_abs_delta_sum_4h day_delta_sum_since_7 "
        "day_abs_delta_sum_since_7 hour_sin hour_cos latitude longitude",
    "TABULAR_HIVE_REGIMES": "rolling_high_recent_activity_regime "
        "rolling_low_recent_activity_regime recent_net_gain_regime recent_net_loss_regime",
    "TABULAR_WEATHER": "temp_c_mean_4h rain_mm_sum_4h solar_wm2_sum_4h "
        "dewpoint_c_mean_4h pressure_change_4h",
    "TABULAR_WEATHER_REGIMES": "weather_dry_regime weather_solar_good_range_regime "
        "weather_temp_good_range_regime",
    "SEQUENTIAL_HIVE": "delta_w abs_delta_w hour_sin hour_cos",
    "STATIC_HIVE": "latitude longitude",
    "SEQUENTIAL_WEATHER": "temp_c rain_mm solar_wm2 dewpoint_c surface_pressure_hpa",
}


def definition_tables(root):
    """Fail explicitly if the model inputs no longer match these definitions."""
    dictionaries = pd.concat([
        pd.read_csv(root / "04_Model_Inputs" / f"{family}_model_features.csv")
        for family in ("tabular", "sequential")
    ], ignore_index=True)
    actual = dict(dictionaries.groupby("model_group", sort=False)["feature"].agg(list))
    expected = {key: value.split() for key, value in FEATURE_GROUPS.items()}
    if actual != expected:
        raise ValueError("Feature dictionaries changed; update the definition templates.")
    weather_thresholds = {
        "good_rain_max_mm_4h": 0.1, "good_solar_min_sum_4h": 2200,
        "good_temp_min_c": 18, "good_temp_max_c": 30,
    }
    for window in WINDOWS:
        path = root / "04_Model_Inputs" / window / "tabular_regime_thresholds.csv"
        thresholds = pd.read_csv(path).set_index("threshold_name")["threshold_value"]
        for name, value in weather_thresholds.items():
            if not np.isclose(thresholds[name], value, rtol=0, atol=1e-12):
                raise ValueError(f"Weather threshold changed: {window}/{name}")
    names = (
        "table_02_era5_variables", "table_06_tabular_inputs",
        "table_07_sequential_inputs", "table_13_continuous_regressors",
        "table_14_regime_indicators", "table_16_sequential_variables",
    )
    return {name: (TEMPLATES / f"{name}.tex").read_text(encoding="utf-8") for name in names}


def sample_rows(root):
    """Count forecast samples, not the extra hourly sequence-context rows."""
    folder = root / "04_Model_Inputs"
    summary = pd.read_csv(folder / "period_summary.csv").set_index("window_name")
    if summary.index.has_duplicates or set(summary.index) != set(WINDOWS):
        raise ValueError("Expected one period-summary row per window.")
    records = []
    for window in WINDOWS:
        for split in ("train", "validation", "test"):
            frame = pd.read_csv(folder / window / f"tabular_{split}.csv",
                                usecols=["hive_id", "ts_hour"], dtype={"hive_id": "string"})
            frame["ts_hour"] = pd.to_datetime(frame["ts_hour"])
            if frame.isna().any().any() or frame.duplicated().any() or frame.empty:
                raise ValueError(f"Invalid sample keys: {window}/{split}")
            start = pd.Timestamp(summary.loc[window, f"{split}_start"])
            end = pd.Timestamp(summary.loc[window, f"{split}_end"])
            dates = frame.ts_hour.dt.normalize()
            if not dates.between(start, end).all():
                raise ValueError(f"Observations outside the configured split: {window}/{split}")
            if len(frame) != int(summary.loc[window, f"{split}_rows"]):
                raise ValueError(f"Stale period summary: {window}/{split}")
            records.append(dict(window=window, split=split, start=start, end=end,
                                observations=len(frame), hives=frame.hive_id.nunique()))
    return pd.DataFrame(records)


def sample_table(records):
    months = ("", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    lines = [r"\begin{table}[H]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.1}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}llrrlrrlrr@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{Training} & \multicolumn{3}{c}{Validation} & \multicolumn{3}{c}{Test} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
             r"Window & Period & Obs. & Hives & Period & Obs. & Hives & Period & Obs. & Hives \\", r"\midrule"]
    for window in WINDOWS:
        cells = [window.title()]
        for split in ("train", "validation", "test"):
            row = records.loc[records.window.eq(window) & records.split.eq(split)].iloc[0]
            period = f"{row.start.day} {months[row.start.month]}--{row.end.day} {months[row.end.month]}"
            cells.extend([period, f"{row.observations:,}", str(row.hives)])
        lines.append(" & ".join(cells) + ROW)
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}%", "}",
        r"\label{tab:chronological_windows}", r"\end{table}", ""])


def collinearity_table(root):
    folder = root / "05_Preliminary_Statistics/multicollinearity_diagnostics"
    summary = pd.read_csv(folder / "multicollinearity_summary.csv")
    vifs = pd.read_csv(folder / "variance_inflation_factors.csv")
    keys = ["window", "feature_block"]
    expected = {(w, b) for w in WINDOWS for b in BLOCKS}
    if summary.duplicated(keys).any() or set(summary[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete or duplicated collinearity summary.")
    lines = [r"\begin{table}[H]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}lllrrrr@{}}", r"\toprule",
        r"Window & Information set & Rank/$p$ & $\kappa(Z)$ & $\max|\rho|$ & Max VIF & \#VIF $\geq 10$ \\", r"\midrule"]
    for window in WINDOWS:
        for block in BLOCKS:
            row = summary.loc[summary.window.eq(window) & summary.feature_block.eq(block)].iloc[0]
            subset = vifs.loc[vifs.window.eq(window) & vifs.feature_block.eq(block)]
            if subset.feature.duplicated().any() or len(subset) != row.n_features or subset.vif.isna().any():
                raise ValueError(f"Incomplete feature VIFs: {window}/{block}")
            if not np.isclose(subset.vif.max(), row.max_vif):
                raise ValueError(f"VIF summary mismatch: {window}/{block}")
            label = r"$\mathit{H}$" if block == "HIVE_CORE" else r"$\mathit{HW}$"
            lines.append(f"{window.title()} & {label} & {int(row['rank'])}/{int(row.n_features)} & "
                         f"{row.condition_number:.2f} & {row.max_absolute_correlation:.3f} & "
                         f"{row.max_vif:.2f} & {int(subset.vif.ge(10).sum())}" + ROW)
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}",
        r"\label{tab:multicollinearity}",
        r"\begin{minipage}{\textwidth}\footnotesize\emph{Notes.} Rank/$p$ reports the rank of the standardized design matrix relative to its number of regressors. $\kappa(Z)$ is its condition number, $\max|\rho|$ the largest absolute contemporaneous pairwise correlation, and Max VIF the largest variance inflation factor.\end{minipage}",
        r"\end{table}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    tables = definition_tables(root)
    records = sample_rows(root)
    tables["table_04_chronological_windows"] = sample_table(records)
    tables["table_15_multicollinearity"] = collinearity_table(root)
    output = args.output_dir or root / "05_Preliminary_Statistics/outputs"
    output.mkdir(parents=True, exist_ok=True)
    for name, latex in tables.items():
        for suffix in ("tex", "txt"):
            (output / f"{name}.{suffix}").write_text(latex, encoding="utf-8")
    records.to_csv(output / "chronological_window_counts.csv", index=False)
    print(f"Saved manuscript Tables 2, 4, 6, 7, 13, 14, 15 and 16 in: {output}")


if __name__ == "__main__":
    main()
