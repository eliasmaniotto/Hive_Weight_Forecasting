"""Print the signal-share LaTeX tables from saved MATLAB outputs, without estimation."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTPUT = HERE


def load_results(suffix=""):
    path = HERE / f"signal_share_signal_var_by_horizon{suffix}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run Signal_to_noise_ratio.m in this folder first.")
    frame = pd.read_csv(path).sort_values("k")
    required = ["k", "N", "OriginStartHour", "OriginEndHour", "SignalShare", "SignalVar"]
    if (not set(required).issubset(frame.columns)
            or frame["k"].tolist() != list(range(1, 7))
            or not np.isfinite(frame[required].to_numpy(float)).all()
            or (frame.N <= 0).any()):
        raise ValueError(f"Incomplete signal-share results: {path}")
    return frame


def horizon_table(frame):
    """The main manuscript uses each horizon's full admissible sample."""
    rows = [
        f"{r.k} & {r.N:,} & {r.OriginStartHour:02d}:00 & {r.OriginEndHour:02d}:00 & "
        f"{r.SignalShare:.4f} & {r.SignalVar:.4f} \\\\"
        for r in frame.itertuples(index=False)
    ]
    return "\n".join([
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\begin{tabular}{@{}rrrrrr@{}}", r"\toprule",
        r"$k$ & $N$ & Start & End & SignalShare & SignalVar \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
        r"\label{tab:signal_statistics}", r"\end{table}", "",
    ])


def main():
    main_results, balanced = load_results(), load_results("_balanced")
    if balanced["N"].nunique() != 1:
        raise ValueError("The balanced sample must have the same size for every horizon.")
    rows = []
    for a, b in zip(main_results.itertuples(), balanced.itertuples()):
        rows.append(
            f"{a.k} & {a.N:,} & {a.SignalShare:.4f} & {a.SignalVar:.4f} & "
            f"{b.N:,} & {b.SignalShare:.4f} & {b.SignalVar:.4f} \\\\"
        )
    latex = "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
        r"& \multicolumn{3}{c}{All feasible origins} & \multicolumn{3}{c}{Balanced sample} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"$k$ & $N$ & Signal share & Signal var. & $N$ & Signal share & Signal var. \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
        r"\begin{minipage}{\linewidth}\vspace{2pt}\footnotesize The balanced comparison holds the set of forecast origins and observations constant across horizons, addressing the horizon-specific sample size of the main comparison. Both use the leave-one-out hive-hour signal estimator.\end{minipage}",
        r"\label{tab:signal_share_balanced}", r"\end{table}", "",
    ])
    main_latex = horizon_table(main_results)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "signal_share_balanced.tex").write_text(latex, encoding="utf-8")
    (OUTPUT / "table_05_signal_statistics.tex").write_text(main_latex, encoding="utf-8")
    print(latex)


if __name__ == "__main__":
    main()
