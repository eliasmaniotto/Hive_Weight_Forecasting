"""Export main-text and appendix PI tables from completed ten-seed results.

No models are fitted and no permutations are repeated. The manuscript needs
booktabs and float. Each table is saved as LaTeX and plain text.
The complete appendix includes group-code definitions and window-by-row results.
Results use compact hive-information and weather-information panels.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "10_Feature_Importance" / "fixed_model_permutation_ten_seed"
MODELS = {
    "TransformerEncoder": ("TE", "Transformer Encoder"),
    "XGBoost": ("XGB", "XGBoost"),
    "TemporalFusionTransformer": ("TFT", "Temporal Fusion Transformer"),
}
WINDOWS = ("early", "mid", "late")
HIVE_GROUPS = ("Hive dynamics", "Signed changes", "Absolute activity", "Geography")
WEATHER_GROUPS = (
    "All weather", "Thermal and moisture", "Rainfall", "Solar radiation", "Surface pressure",
)
BLOCKS = {
    "HIVE_CORE": HIVE_GROUPS,
    "HIVE_PLUS_WEATHER": HIVE_GROUPS + WEATHER_GROUPS,
}
APPENDIX_MODELS = ("XGBoost", "TransformerEncoder", "TemporalFusionTransformer")
GROUP_CODES = {
    "Signed changes": "SC",
    "Absolute activity": "AA",
    "Hive dynamics": "HD",
    "Geography": "G",
    "Thermal and moisture": "TM",
    "Rainfall": "R",
    "Solar radiation": "SR",
    "Surface pressure": "SP",
    "All weather": "AW",
}
GROUP_DESCRIPTIONS = {
    "Signed changes": (
        "Current and lagged signed changes, the previous-day target, the same-day net "
        "accumulation, and the net-gain and net-loss indicators.",
        r"Complete 25-hour trajectory of $\Delta w$.",
    ),
    "Absolute activity": (
        "Recent and same-day absolute-movement aggregates and their activity-regime indicators.",
        r"Complete 25-hour trajectory of $|\Delta w|$.",
    ),
    "Hive dynamics": (
        "Joint permutation of all signed-change and absolute-activity regressors.",
        r"Joint permutation of the $\Delta w$ and $|\Delta w|$ trajectories.",
    ),
    "Geography": (
        "Latitude and longitude, permuted jointly.",
        "Latitude and longitude from the static branch, permuted jointly.",
    ),
    "Thermal and moisture": (
        "Four-hour mean temperature, its range indicator, and four-hour mean dew point.",
        "Complete 25-hour temperature and dew-point trajectories.",
    ),
    "Rainfall": (
        "Four-hour rainfall and the dry-condition indicator.",
        "Complete 25-hour rainfall trajectory.",
    ),
    "Solar radiation": (
        "Four-hour solar radiation and its regime indicator.",
        "Complete 25-hour solar-radiation trajectory.",
    ),
    "Surface pressure": (
        "Four-hour pressure change.",
        "Complete 25-hour surface-pressure trajectory.",
    ),
    "All weather": (
        "Joint permutation of all the preceding weather regressors.",
        "Joint permutation of all five weather trajectories.",
    ),
}
KEYS = ["model", "information_set", "window", "feature_group"]
ROW = r" \\"


def read_summary(path):
    summary = pd.read_csv(path)
    expected = {
        (model, block, window, group)
        for model in MODELS for block, groups in BLOCKS.items()
        for window in WINDOWS for group in groups
    }
    actual = set(summary[KEYS].itertuples(index=False, name=None))
    if actual != expected or summary.duplicated(KEYS).any():
        raise RuntimeError("Expected exactly 117 unique fixed-model PI summary rows.")
    values = summary[["baseline_mse", "importance_pct_mean", "importance_pct_seed_sd"]]
    if not np.isfinite(values.to_numpy(float)).all():
        raise RuntimeError("PI results contain non-finite values.")
    if (summary["baseline_mse"] <= 0).any() or (summary["importance_pct_seed_sd"] < 0).any():
        raise RuntimeError("Invalid baseline MSE or between-seed standard deviation.")
    if not summary["n_seeds"].eq(10).all() or not summary["n_permutations"].eq(50).all():
        raise RuntimeError("Expected ten seeds and five permutations per seed in every group.")
    for _, case in summary.groupby(KEYS[:3]):
        if not np.allclose(case["baseline_mse"], case["baseline_mse"].iloc[0], rtol=0, atol=1e-12):
            raise RuntimeError("Groups from the same fitted case have different baselines.")
    return summary.set_index(KEYS)


def number(value):
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text


def importance(summary, model, block, window, group):
    row = summary.loc[(model, block, window, group)]
    return rf"${number(row.importance_pct_mean)}\;({number(row.importance_pct_seed_sd)})$"


def table_start(columns, header):
    return [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.15}",
        rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule", header + ROW, r"\midrule",
    ]


def table_end(lines, label):
    return "\n".join(lines + [
        r"\bottomrule", r"\end{tabular}",
        rf"\label{{{label}}}", r"\end{table}",
    ]) + "\n"


def main_table(summary):
    lines = table_start(
        "lllrrrr",
        r"\textbf{Model} & \textbf{Window} & \textbf{Set} & \textbf{MSE} & \textbf{Hive dynamics}"
        r" & \textbf{All weather} & \textbf{Geography}",
    )
    for model, (short_name, _) in MODELS.items():
        if model != next(iter(MODELS)):
            lines.append(r"\addlinespace")
        for index, window in enumerate(WINDOWS):
            for block in BLOCKS:
                hive_only = block == "HIVE_CORE"
                baseline = summary.loc[(model, block, window, "Hive dynamics"), "baseline_mse"]
                cells = [
                    short_name if index == 0 and hive_only else "",
                    window.capitalize() if hive_only else "",
                    "H" if hive_only else "H+W",
                    f"{baseline:.4f}",
                    importance(summary, model, block, window, "Hive dynamics"),
                    "---" if hive_only else importance(summary, model, block, window, "All weather"),
                    importance(summary, model, block, window, "Geography"),
                ]
                lines.append(" & ".join(cells) + ROW)
    return table_end(
        lines,
        "tab:pi_main_results",
    )


def appendix_table(summary, model):
    short_name, full_name = MODELS[model]
    hive_header = " & ".join(
        [r"\textbf{Window}", r"\textbf{Set}"]
        + [rf"\textbf{{{GROUP_CODES[group]}}}" for group in HIVE_GROUPS]
    )
    lines = table_start("lrrrrr", hive_header)
    lines.insert(-2, r"\multicolumn{6}{@{}l}{\textit{Panel A: Hive-information groups}}" + ROW)
    for window in WINDOWS:
        for block in BLOCKS:
            hive_only = block == "HIVE_CORE"
            cells = [window.capitalize() if hive_only else "", "H" if hive_only else "H+W"]
            cells += [importance(summary, model, block, window, group) for group in HIVE_GROUPS]
            lines.append(" & ".join(cells) + ROW)
    lines += [
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textit{Panel B: Weather-information groups (H+W)}}" + ROW,
        " & ".join([r"\textbf{Window}"] + [
            rf"\textbf{{{GROUP_CODES[group]}}}" for group in WEATHER_GROUPS
        ]) + ROW,
        r"\midrule",
    ]
    for window in WINDOWS:
        cells = [window.capitalize()] + [
            importance(summary, model, "HIVE_PLUS_WEATHER", window, group)
            for group in WEATHER_GROUPS
        ]
        lines.append(" & ".join(cells) + ROW)
    return table_end(
        lines,
        f"tab:pi_{short_name.lower()}_appendix",
    )


def group_definition_table(weather=False):
    groups = (
        ("Thermal and moisture", "Rainfall", "Solar radiation", "Surface pressure", "All weather")
        if weather else ("Signed changes", "Absolute activity", "Hive dynamics", "Geography")
    )
    lines = table_start(
        r"p{0.06\textwidth}p{0.18\textwidth}p{0.38\textwidth}p{0.28\textwidth}",
        r"\textbf{Code} & \textbf{Group} & \textbf{Tabular models} & \textbf{Sequential models}",
    )
    for index, group in enumerate(groups):
        if index:
            lines.append(r"\addlinespace")
        tabular, sequential = GROUP_DESCRIPTIONS[group]
        lines.append(" & ".join([GROUP_CODES[group], group, tabular, sequential]) + ROW)
    prefix = "Weather" if weather else "Hive"
    return table_end(
        lines,
        "tab:pi_weather_groups" if weather else "tab:pi_hive_groups",
    )


def appendix_section(tables):
    return "\n\n".join([
        r"\section{Permutation-importance details}" + "\n" + r"\label{App:PI}",
        "This Appendix provides additional information on the groups used in the "
        r"permutation-importance analysis of Section~\ref{sec:permutation_importance} "
        "and reports the detailed results for XGB, TE and TFT across all three "
        "test windows and both information sets.",
        r"\subsection{Information groups}",
        "The following tables define the information groups and the short codes "
        "used in the results tables. These codes identify groups of inputs, "
        "rather than individual regressors.",
        tables["table_pi_hive_groups"],
        tables["table_pi_weather_groups"],
        r"\subsection{Detailed results}",
        "Each table considers one fixed architecture, with test windows on the rows. "
        "Panel A reports the hive-information groups under H and H+W, while Panel B "
        "reports the weather-information groups under H+W. Values are mean percentage "
        "increases in test MSE, with between-seed standard deviations in parentheses. "
        "Five permutations are averaged within each of ten fitted seeds before "
        "computing the reported mean and standard deviation. Joint groups and their "
        "components are not additive. Negative values indicate lower MSE after "
        "permutation; standard deviations are not confidence intervals.",
        tables["tables_pi_appendix"],
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=RESULTS / "fixed_model_permutation_summary.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    summary = read_summary(args.summary)
    tables = {"table_pi_main_results": main_table(summary)}
    tables["table_pi_hive_groups"] = group_definition_table()
    tables["table_pi_weather_groups"] = group_definition_table(weather=True)
    for model in APPENDIX_MODELS:
        short_name, _ = MODELS[model]
        tables[f"table_pi_{short_name.lower()}_appendix"] = appendix_table(summary, model)
    tables["tables_pi_appendix"] = "\n".join(
        tables[f"table_pi_{MODELS[model][0].lower()}_appendix"] for model in APPENDIX_MODELS
    )
    tables["appendix_permutation_importance"] = appendix_section(tables)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in tables.items():
        for extension in ("tex", "txt"):
            (args.output_dir / f"{name}.{extension}").write_text(content, encoding="utf-8")
    print(f"Saved one main-text table and three appendix tables (TEX/TXT) in: {args.output_dir}")
    print("Also saved tables_pi_appendix.tex/.txt containing the three appendix tables together.")
    print("Full five-table appendix: appendix_permutation_importance.tex/.txt")


if __name__ == "__main__":
    main()
