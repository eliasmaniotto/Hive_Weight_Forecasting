"""Export accuracy, compact/full DM, weather DM and MCS from saved results.

This script is presentation-only. It does not fit models or rerun statistical
tests. Every table is written to a separate LaTeX file. The DM appendix combines
all three windows, with H above the diagonal and HW below it in each matrix.
The MCS table is also saved as a plain-text copy containing the same LaTeX.
The LaTeX document must load the booktabs and float packages.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


# %% 1. Settings: input folders, model order and printed labels
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "06_Models"
TESTS_DIR = ROOT / "07_Statistical_Tests"
OUTPUT_DIR = TESTS_DIR / "manuscript_tables"
sys.path.insert(0, str(MODELS_DIR))

import model_config as cfg


WINDOWS = tuple(cfg.WINDOWS)
BASE_MODELS = (
    "LinearRegression",
    "ElasticNet",
    "RandomForest",
    "XGBoost",
    "FNN",
    "LSTM",
    "TransformerEncoder",
)
MODELS = BASE_MODELS + ("TemporalFusionTransformer",)
BLOCKS = ("HIVE_CORE", "HIVE_PLUS_WEATHER")
STOCHASTIC_MODELS = set(BASE_MODELS[2:])

MODEL_LABELS = {
    "LinearRegression": "Linear Regression",
    "ElasticNet": "Elastic Net",
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
    "FNN": "FNN",
    "LSTM": "LSTM",
    "TransformerEncoder": "Transformer Encoder",
    "TemporalFusionTransformer": "TFT",
}
DM_LABELS = {
    "LinearRegression": "Linear Reg.",
    "ElasticNet": "Elastic Net",
    "RandomForest": "RF",
    "XGBoost": "XGB",
    "FNN": "FNN",
    "LSTM": "LSTM",
    "TransformerEncoder": "TE",
    "TemporalFusionTransformer": "TFT",
}
MCS_LABELS = {
    **MODEL_LABELS,
    "RandomForest": "RF",
    "XGBoost": "XGB",
    "TransformerEncoder": "TE",
    "TemporalFusionTransformer": "TFT",
}
LATEX_ROW = r" \\"


# %% 2. Read and validate deterministic metrics and ten-seed summaries
def read_model_metrics() -> pd.DataFrame:
    """Read one row for every window, model, and information set."""
    frames = []
    for window in WINDOWS:
        for family in ("tabular", "sequential"):
            path = (
                MODELS_DIR
                / f"results/{family}"
                / f"run_{window}"
                / f"{family}_metrics_by_window_4h.csv"
            )
            frame = pd.read_csv(path)
            frames.append(frame)

    metrics = pd.concat(frames, ignore_index=True)
    metrics["window_name"] = metrics["window_name"].str.lower()
    keys = ["window_name", "model", "feature_block"]
    expected = {
        (window, model, block)
        for window in WINDOWS
        for model in BASE_MODELS
        for block in BLOCKS
    }
    found = set(metrics[keys].itertuples(index=False, name=None))
    if found != expected or metrics.duplicated(keys).any():
        raise RuntimeError("The saved model-metric panel is incomplete or duplicated.")
    return metrics


def read_seed_summary() -> pd.DataFrame:
    """Read the ten-seed summaries used for stochastic-model reporting."""
    path = MODELS_DIR / "results" / "seed_summary.csv"
    summary = pd.read_csv(path).rename(columns={"window": "window_name"})
    keys = ["window_name", "model", "feature_block"]
    expected = {
        (window, model, block)
        for window in WINDOWS
        for model in STOCHASTIC_MODELS
        for block in BLOCKS
    }
    found = set(summary[keys].itertuples(index=False, name=None))
    if found != expected or not summary["n_seeds"].eq(10).all():
        raise RuntimeError("The ten-seed model summary is incomplete.")
    return summary


def read_tft_summary() -> pd.DataFrame:
    """Read the completed TFT fits without treating them as legacy model files."""
    path = MODELS_DIR / "results/tft" / "tft_summary.csv"
    summary = pd.read_csv(path).rename(columns={
        "window": "window_name",
        "test_RMSE_mean": "report_RMSE",
        "test_MAE_mean": "report_MAE",
        "test_R2_mean": "report_R2",
        "test_R2_sd": "report_R2_sd",
    })
    keys = ["window_name", "model", "feature_block"]
    expected = {
        (window, "TemporalFusionTransformer", block)
        for window in WINDOWS for block in BLOCKS
    }
    found = set(summary[keys].itertuples(index=False, name=None))
    metric_columns = ["report_RMSE", "report_MAE", "report_R2", "report_R2_sd"]
    if (found != expected or summary.duplicated(keys).any()
            or not summary["n_seeds"].eq(10).all()
            or not np.isfinite(summary[metric_columns].to_numpy(float)).all()):
        raise RuntimeError("The ten-seed TFT summary is incomplete or invalid.")
    return summary[keys + metric_columns]


def reporting_metrics() -> pd.DataFrame:
    """Use single-fit metrics for deterministic models and ten-seed means otherwise."""
    report = read_model_metrics().merge(
        read_seed_summary()[
            [
                "window_name",
                "model",
                "feature_block",
                "rmse_mean",
                "mae_mean",
                "r2_mean",
                "r2_sd",
            ]
        ],
        on=["window_name", "model", "feature_block"],
        how="left",
        validate="one_to_one",
    )
    stochastic = report["model"].isin(STOCHASTIC_MODELS)
    for metric in ("RMSE", "MAE", "R2"):
        report[f"report_{metric}"] = report[f"test_{metric}"]
        report.loc[stochastic, f"report_{metric}"] = report.loc[
            stochastic, f"{metric.lower()}_mean"
        ]
    report["report_R2_sd"] = np.nan
    report.loc[stochastic, "report_R2_sd"] = report.loc[stochastic, "r2_sd"]
    if report.loc[stochastic, ["report_RMSE", "report_MAE", "report_R2"]].isna().any().any():
        raise RuntimeError("A stochastic model is missing ten-seed metrics.")
    return pd.concat([report, read_tft_summary()], ignore_index=True, sort=False)


# %% 3. Evaluate the benchmarks on the same test observations as the models
def regression_metrics(y_true, y_pred) -> dict:
    error = np.asarray(y_true, float) - np.asarray(y_pred, float)
    mse = float(np.mean(error**2))
    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(np.mean(np.abs(error))),
        "R2": 1.0 - float(np.sum(error**2)) / denominator,
    }


def benchmark_metrics(window: str) -> dict[str, dict]:
    """Evaluate both benchmarks on the exact model test observations."""
    input_path = ROOT / "04_Model_Inputs" / window / "tabular_test.csv"
    prediction_path = (
        MODELS_DIR
        / "results/tabular"
        / f"run_{window}"
        / "tabular_test_predictions_4h.csv"
    )
    inputs = pd.read_csv(input_path, low_memory=False)
    predictions = pd.read_csv(prediction_path, low_memory=False)
    predictions = predictions[
        predictions["model"].eq("LinearRegression")
        & predictions["feature_block"].eq("HIVE_CORE")
    ][[cfg.HIVE_COL, cfg.TIME_COL, "y_true"]].copy()

    for frame in (inputs, predictions):
        frame[cfg.HIVE_COL] = frame[cfg.HIVE_COL].astype("string").str.strip()
        frame[cfg.TIME_COL] = pd.to_datetime(frame[cfg.TIME_COL])
    keys = [cfg.HIVE_COL, cfg.TIME_COL]
    if inputs.duplicated(keys).any() or predictions.duplicated(keys).any():
        raise RuntimeError(f"Duplicated benchmark keys in {window}.")

    source = inputs[keys + [cfg.TARGET_COL, "target_same_hour_l1d"]]
    aligned = predictions.merge(source, on=keys, how="inner", validate="one_to_one")
    if len(aligned) != len(predictions) or aligned.isna().any().any():
        raise RuntimeError(f"Benchmark inputs do not cover the {window} test set.")
    if not np.allclose(aligned["y_true"], aligned[cfg.TARGET_COL], atol=1e-10, rtol=0):
        raise RuntimeError(f"Benchmark and model targets differ in {window}.")

    y_true = aligned["y_true"].to_numpy(float)
    return {
        "zero": regression_metrics(y_true, np.zeros(len(y_true))),
        "seasonal": regression_metrics(
            y_true, aligned["target_same_hour_l1d"].to_numpy(float)
        ),
    }


# %% 4. Table 8: forecasting accuracy and improvement over benchmarks
def metric_cell(value: float, sd: float, bold: bool) -> str:
    text = f"{value:.4f}"
    if pd.notna(sd):
        text += f" ({sd:.4f})"
    return rf"\textbf{{{text}}}" if bold else text


def table_08_forecasting_results(report: pd.DataFrame) -> str:
    """Build the complete forecasting-results table in the manuscript."""
    lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.02}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{RMSE}} & \multicolumn{2}{c}{\textbf{MAE}} & \multicolumn{2}{c}{$\mathbf{R^2}$} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r"\textbf{Model} & \textbf{H} & \textbf{H+W} & \textbf{H} & \textbf{H+W} & \textbf{H} & \textbf{H+W} \\",
        r"\midrule",
    ]

    for window_number, window in enumerate(WINDOWS):
        rows = report[report["window_name"].eq(window)].copy()
        dates = rows.iloc[0]
        start = pd.Timestamp(dates.test_start)
        end = pd.Timestamp(dates.test_end)
        date_label = (
            f"{start.day} {start.strftime('%B')}--{end.day} {end.strftime('%B')}"
        )
        lines.append(
            rf"\multicolumn{{7}}{{@{{}}l}}{{\textbf{{{window.capitalize()} window}}"
            rf"\quad {date_label}}} \\"
        )

        benchmarks = benchmark_metrics(window)
        for name, label in (
            ("zero", r"Naive benchmark $\widehat{y}_{i,t}=0$"),
            ("seasonal", r"Seasonal naive $\widehat{y}_{i,t}=y_{i,t-24}$"),
        ):
            values = benchmarks[name]
            lines.append(
                rf"\quad {label} & "
                f"{values['RMSE']:.4f} & --- & {values['MAE']:.4f} & --- & "
                f"{values['R2']:.4f} & --- " + LATEX_ROW
            )

        best = {}
        for block in BLOCKS:
            block_rows = rows[rows["feature_block"].eq(block)]
            best[(block, "RMSE")] = block_rows.loc[block_rows["report_RMSE"].idxmin(), "model"]
            best[(block, "MAE")] = block_rows.loc[block_rows["report_MAE"].idxmin(), "model"]
            best[(block, "R2")] = block_rows.loc[block_rows["report_R2"].idxmax(), "model"]

        indexed = rows.set_index(["model", "feature_block"])
        for model in MODELS:
            cells = [MODEL_LABELS[model]]
            for metric in ("RMSE", "MAE", "R2"):
                for block in BLOCKS:
                    row = indexed.loc[(model, block)]
                    sd = row.report_R2_sd if metric == "R2" else np.nan
                    cells.append(metric_cell(
                        row[f"report_{metric}"], sd, model == best[(block, metric)]
                    ))
            lines.append(" & ".join(cells) + LATEX_ROW)

        # Each improvement uses the best unrounded value in its own metric column.
        for name, label in (("zero", "naive"), ("seasonal", "seasonal naive")):
            cells = [rf"\quad \emph{{Best by metric vs. {label}}}"]
            for metric in ("RMSE", "MAE"):
                baseline = benchmarks[name][metric]
                for block in BLOCKS:
                    value = indexed.loc[(best[(block, metric)], block), f"report_{metric}"]
                    improvement = 100 * (baseline - value) / baseline
                    cells.append(rf"{improvement:+.2f}\%")
            lines.append(" & ".join(cells) + " & --- & --- " + LATEX_ROW)
        if window_number < len(WINDOWS) - 1:
            lines.append(r"\addlinespace[3pt]")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\label{tab:combined_forecasting_results}",
        r"\begin{minipage}{0.98\textwidth}",
        r"\scriptsize",
        r"\emph{Notes.} H denotes hive only and H+W hive plus weather; TFT denotes Temporal Fusion Transformer. For Random Forest, XGBoost, FNN, LSTM, Transformer Encoder, and TFT, RMSE and MAE are ten-seed means, while $R^2$ is reported as mean (standard deviation). Linear Regression, Elastic Net, and the benchmarks are deterministic single estimates. Bold type identifies the best mean value in each metric column. Each closing-row percentage uses the best model in its own metric column. Positive percentages indicate lower mean RMSE or MAE than the corresponding benchmark.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# %% 5. Compact DM table: the RMSE-selected model versus Linear Regression
def significance_stars(p_value: float) -> str:
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""


def selected_dm_comparisons(report: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Select by unrounded mean test RMSE, exactly as in the accuracy table."""
    records = []
    for window in WINDOWS:
        for block in BLOCKS:
            candidates = report[report.window_name.eq(window) & report.feature_block.eq(block)]
            if candidates.model.duplicated().any() or set(candidates.model) != set(MODELS):
                raise ValueError(f"Incomplete accuracy panel: {window}/{block}")
            if not np.isfinite(candidates.report_RMSE).all():
                raise ValueError(f"Invalid accuracy metric: {window}/{block}")
            best = candidates.loc[candidates.report_RMSE.idxmin()]
            rows = results[results.run_label.eq(window) & results.feature_block.eq(block)]
            direct = rows[rows.model_a.eq("LinearRegression") & rows.model_b.eq(best.model)]
            reverse = rows[rows.model_b.eq("LinearRegression") & rows.model_a.eq(best.model)]
            statistic, p_value = np.nan, np.nan
            if best.model != "LinearRegression":
                if len(direct) + len(reverse) != 1:
                    raise ValueError(f"Missing or duplicated DM comparison: {window}/{block}/{best.model}")
                pair = (direct if len(direct) else reverse).iloc[0]
                statistic = float(pair.dm_stat) * (1 if len(direct) else -1)
                p_value = float(pair.p_value_two_sided)
                if not np.isfinite([statistic, p_value]).all() or not 0 <= p_value <= 1:
                    raise ValueError(f"Invalid saved DM comparison: {window}/{block}")
            records.append(dict(window=window, feature_block=block, model=best.model,
                                mean_test_rmse=best.report_RMSE, dm_stat=statistic,
                                p_value_two_sided=p_value))
    return pd.DataFrame(records)


def table_selected_dm(selected: pd.DataFrame) -> str:
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\begin{tabular}{@{}lllr@{}}", r"\toprule",
             r"Window & Information set & Best model & DM vs. Linear Regression \\", r"\midrule"]
    for row in selected.itertuples(index=False):
        block = r"$\mathit{H}$" if row.feature_block == "HIVE_CORE" else r"$\mathit{HW}$"
        statistic = "---" if pd.isna(row.dm_stat) else f"{row.dm_stat:.3f}"
        stars = significance_stars(row.p_value_two_sided)
        if stars:
            statistic += rf"\textsuperscript{{{stars}}}"
        lines.append(f"{row.window.title()} & {block} & {DM_LABELS[row.model]} & {statistic}" + LATEX_ROW)
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}",
        r"\label{tab:dm_summary}", r"\end{table}"])


# %% 6. Full pairwise DM matrices and the combined appendix table
def dm_pair(results: pd.DataFrame, block: str, row_model: str, column_model: str) -> tuple[float, float]:
    """Read one saved comparison, oriented as row loss minus column loss."""
    direct = results[
        results["feature_block"].eq(block)
        & results["model_a"].eq(row_model)
        & results["model_b"].eq(column_model)
    ]
    reverse = results[
        results["feature_block"].eq(block)
        & results["model_a"].eq(column_model)
        & results["model_b"].eq(row_model)
    ]
    if len(direct) + len(reverse) != 1:
        raise RuntimeError(f"Missing or duplicated DM pair: {block}/{row_model}/{column_model}")
    if len(direct) == 1:
        row = direct.iloc[0]
        statistic = float(row.dm_stat)
    else:
        row = reverse.iloc[0]
        statistic = -float(row.dm_stat)
    p_value = float(row.p_value_two_sided)
    if not np.isfinite([statistic, p_value]).all() or not 0 <= p_value <= 1:
        raise RuntimeError(f"Invalid DM pair: {block}/{row_model}/{column_model}")
    return statistic, p_value


def table_dm_all(results: pd.DataFrame) -> str:
    """Combine the three windows: H above the diagonal, HW below it."""
    labels = {**DM_LABELS, "LinearRegression": "Linear Regression", "XGBoost": "XGBoost"}
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.0}",
        rf"\begin{{tabular}}{{@{{}}l{'r' * len(MODELS)}@{{}}}}", r"\toprule",
        "Model & " + " & ".join(labels[model] for model in MODELS) + LATEX_ROW,
        r"\midrule",
    ]
    for window_number, window in enumerate(WINDOWS):
        rows = results[results["run_label"].eq(window)]
        lines.append(rf"\multicolumn{{{len(MODELS) + 1}}}{{@{{}}l}}{{\textit{{{window.title()} window}}}}\\")
        for row_number, row_model in enumerate(MODELS):
            cells = [labels[row_model]]
            for column_number, column_model in enumerate(MODELS):
                if row_number == column_number:
                    cells.append("---")
                    continue
                block = "HIVE_CORE" if column_number > row_number else "HIVE_PLUS_WEATHER"
                statistic, p_value = dm_pair(rows, block, row_model, column_model)
                value = f"{statistic:.3f}"
                if statistic < 0:
                    value = f"${value}$"
                stars = significance_stars(p_value)
                cells.append(value + (rf"\textsuperscript{{{stars}}}" if stars else ""))
            lines.append(" & ".join(cells) + LATEX_ROW)
        if window_number < len(WINDOWS) - 1:
            lines.append(r"\midrule")
    return "\n".join(lines + [
        r"\bottomrule", r"\end{tabular}",
        r"\label{tab:dm_all}", r"\end{table}",
    ])


# %% 7. Table 12: H versus HW for the same model
def table_12_weather_dm(results: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{Early}}"
        r" & \multicolumn{2}{c}{\textbf{Mid}}"
        r" & \multicolumn{2}{c}{\textbf{Late}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r"\textbf{Model}"
        r" & \textbf{$\Delta$MSE (\%)} & \textbf{DM}"
        r" & \textbf{$\Delta$MSE (\%)} & \textbf{DM}"
        r" & \textbf{$\Delta$MSE (\%)} & \textbf{DM} \\",
        r"\midrule",
    ]
    for model in MODELS:
        cells = []
        for window in WINDOWS:
            row = results[
                results["window"].eq(window) & results["model"].eq(model)
            ]
            if len(row) != 1:
                raise RuntimeError(f"Missing weather DM row: {window}/{model}")
            row = row.iloc[0]
            stars = significance_stars(float(row.p_value_two_sided))
            dm = f"{float(row.dm_statistic):.3f}" + (
                f"^{{{stars}}}" if stars else ""
            )
            reduction = float(row.mse_reduction_pct)
            reduction_text = "0.00" if abs(reduction) < 0.005 else f"{reduction:+.2f}"
            cells.extend([
                "$" + reduction_text + "$",
                "$" + dm + "$",
            ])
        lines.append(f"{MODEL_LABELS[model]} & " + " & ".join(cells) + LATEX_ROW)
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\label{tab:weather_information_dm}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# %% 8. Table 13: 90% and 75% Model Confidence Sets
def mcs_names(value: str) -> str:
    return ", ".join(MCS_LABELS[name.strip()] for name in value.split(","))


def table_13_mcs(results: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}llll@{}}",
        r"\toprule",
        r"\textbf{Window} & \textbf{Set} & \textbf{90\% MCS} & \textbf{75\% MCS} \\",
        r"\midrule",
    ]
    for window_number, window in enumerate(WINDOWS):
        for block in BLOCKS:
            rows = results[
                results["run_label"].eq(window)
                & results["feature_block"].eq(block)
            ]
            row_90 = rows[np.isclose(rows["confidence_level"], 0.90)]
            row_75 = rows[np.isclose(rows["confidence_level"], 0.75)]
            if len(row_90) != 1 or len(row_75) != 1:
                raise RuntimeError(f"Incomplete MCS rows: {window}/{block}")
            row_90, row_75 = row_90.iloc[0], row_75.iloc[0]
            compared = {name.strip() for name in row_90.models_compared.split(",")}
            if compared != set(MODELS):
                raise RuntimeError(f"MCS was not run with all eight models: {window}/{block}.")
            set_label = r"$\mathit{H}$" if block == "HIVE_CORE" else r"$\mathit{HW}$"
            lines.append(
                f"{window.capitalize()} & {set_label} & "
                f"{mcs_names(row_90.mcs_models)} & {mcs_names(row_75.mcs_models)} \\\\"
            )
        if window_number < len(WINDOWS) - 1:
            lines.append(r"\addlinespace")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\label{tab:mcs_compact}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# %% 9. Read the saved test results and write all table files
def main() -> None:
    report = reporting_metrics()
    dm = pd.read_csv(
        TESTS_DIR
        / "diebold_mariano_results"
        / "combined_separate_windows"
        / "diebold_mariano_results.csv"
    )
    weather_dm = pd.read_csv(
        TESTS_DIR / "weather_information_dm_results" / "weather_information_dm_results.csv"
    )
    mcs = pd.read_csv(
        TESTS_DIR
        / "model_confidence_set_results"
        / "combined_separate_windows"
        / "model_confidence_set_summary.csv"
    )

    selected = selected_dm_comparisons(report, dm)
    tables = {
        "table_selected_dm_vs_linear.tex": table_selected_dm(selected),
        "table_08_combined_forecasting_results.tex": table_08_forecasting_results(report),
        "table_12_weather_information_dm.tex": table_12_weather_dm(weather_dm),
        "table_13_model_confidence_set.tex": table_13_mcs(mcs),
    }
    for name in ("table_selected_dm_vs_linear", "table_13_model_confidence_set"):
        tables[f"{name}.txt"] = tables[f"{name}.tex"]
    dm_appendix = table_dm_all(dm)
    tables["tables_dm_appendix.tex"] = dm_appendix
    tables["tables_08_to_13.tex"] = "\n\n".join([
        tables["table_08_combined_forecasting_results.tex"],
        dm_appendix,
        tables["table_12_weather_information_dm.tex"],
        tables["table_13_model_confidence_set.tex"],
    ])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in tables.items():
        (OUTPUT_DIR / filename).write_text(content + "\n", encoding="utf-8")
    selected.to_csv(OUTPUT_DIR / "selected_dm_vs_linear.csv", index=False)
    print(f"Saved accuracy, DM and MCS tables in: {OUTPUT_DIR}")
    print(f"Compact DM comparison: {OUTPUT_DIR / 'table_selected_dm_vs_linear.tex'}")
    print(f"MCS table (LaTeX in plain text): {OUTPUT_DIR / 'table_13_model_confidence_set.txt'}")
    print(f"Combined DM table (Early, Mid, Late): {OUTPUT_DIR / 'tables_dm_appendix.tex'}")


if __name__ == "__main__":
    main()
