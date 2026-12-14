"""Print the current oracle RMSE/DM table: indicator XGB plus unchanged TE/TFT.

Reads verified completed fits only. Never trains and never reads old XGB fits.
Output: current_results/table_oracle_weather_results.tex and .txt, plus CSVs.
Run this file directly; no options are required.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


WINDOWS = ("early", "mid", "late")
MODELS = {
    "XGB": "XGBoost",
    "TE": "TransformerEncoder",
    "TFT": "TemporalFusionTransformer",
}
SEEDS = {42, 0, 1, 2, 3, 4, 5, 6, 7, 8}


def oracle_dm(frames, root):
    """Use the main DM implementation on paired seed-mean squared losses.

    Seeds are averaged within each hive/origin, then hives within each origin.
    Thus the test has 98 date-hour groups, not 980 seed/origin observations.
    """
    folder = root / "07_Statistical_Tests"
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("oracle_main_dm", folder / "01_Diebold_Mariano.py")
    dm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dm)
    if len(frames) != 10:
        raise ValueError("Oracle DM requires exactly ten paired seed prediction files.")
    parts, reference = [], None
    keys = ["hive_id", "ts_hour"]
    seeds = set()
    for frame in frames:
        part = frame.copy()
        part["ts_hour"] = pd.to_datetime(part["ts_hour"], errors="raise")
        part = part.sort_values(keys).reset_index(drop=True)
        if part[keys].isna().any().any() or part.duplicated(keys).any():
            raise ValueError("Invalid hive/origin keys for oracle DM.")
        if part.seed.nunique() != 1 or part.seed.iloc[0] in seeds:
            raise ValueError("Duplicated or mixed seeds in oracle predictions.")
        seeds.add(part.seed.iloc[0])
        values = part[["y_true", "baseline_y_true", "y_pred", "baseline_y_pred"]].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite oracle or HW predictions.")
        np.testing.assert_allclose(part.y_true, part.baseline_y_true, rtol=0, atol=1e-10)
        if reference is not None:
            pd.testing.assert_frame_equal(part[keys], reference[keys])
            np.testing.assert_allclose(part.y_true, reference.y_true, rtol=0, atol=1e-10)
        else:
            reference = part
        part["loss_hw"] = (part.baseline_y_pred - part.y_true) ** 2
        part["loss_oracle"] = (part.y_pred - part.y_true) ** 2
        parts.append(part[keys + ["loss_hw", "loss_oracle"]])
    if seeds != SEEDS:
        raise ValueError("Oracle DM seed set differs from the original HW seed set.")
    per_hive = pd.concat(parts).groupby(keys, as_index=False)[["loss_hw", "loss_oracle"]].mean()
    grouped = per_hive.groupby("ts_hour", as_index=False).agg(
        loss_hw=("loss_hw", "mean"), loss_oracle=("loss_oracle", "mean"),
        n_hives=("hive_id", "nunique"),
    )
    dates = grouped.ts_hour.dt.normalize().unique()
    expected = pd.DatetimeIndex([
        day + pd.Timedelta(hours=hour)
        for day in pd.date_range(grouped.ts_hour.min().normalize(), periods=14)
        for hour in range(9, 16)
    ])
    if len(dates) != 14 or not pd.DatetimeIndex(grouped.ts_hour).equals(expected):
        raise ValueError("Oracle DM requires the complete 14-day, seven-origin test window.")
    result = dm.dm_test(grouped.loss_hw, grouped.loss_oracle)
    if not np.isfinite([result["dm_stat"], result["p_value_two_sided"]]).all():
        raise ValueError("Oracle DM has a degenerate long-run variance.")
    grouped["loss_difference_hw_minus_oracle"] = grouped.loss_hw - grouped.loss_oracle
    return result, grouped


def collect(root):
    """Return RMSE/DM comparisons, source checksums and grouped DM losses.

    ``provenance`` records the hashes of the contracts and seed metrics used.
    No model is fitted or loaded for prediction: only saved files are read.
    """
    sys.path.insert(0, str(root / "06_Models"))
    sys.path.insert(0, str(root / "11_Oracle_Weather"))
    import oracle_data as inputs
    import run_oracle_weather as legacy

    # Keep the original checksum convention used when TE/TFT were estimated.
    legacy.inputs = inputs
    reports, provenance, grouped_losses = [], {}, []
    for window in WINDOWS:
        for short, model in MODELS.items():
            # XGB includes indicators; TE/TFT retain the five-summary experiment.
            kind = "results_indicators" if short == "XGB" else "results"
            folder = root / "11_Oracle_Weather" / kind / window / short
            contract_path = folder / "run_contract.json"
            contract = inputs.load_json(contract_path)
            expected_experiment = (
                "fixed_hw_oracle_indicators_v2" if short == "XGB" else "fixed_hw_oracle_v1"
            )
            if contract["experiment"] != expected_experiment or contract["smoke"]:
                raise ValueError(f"Wrong experiment or smoke results: {folder}")

            # A contract identifies the exact data and code behind the saved fits.
            for path, expected in contract["source_sha256"].items():
                local_path = inputs.source_history.resolve_path(path, root)
                if inputs.file_hash(local_path) != expected:
                    raise ValueError(f"Changed source: {path}")
            inputs.source_history.verify_code(
                contract["code_sha256"],
                runner_path=legacy.__file__ if short != "XGB" else None,
                root=root,
            )

            files = list(folder.glob("seed_*_metrics.json"))
            metrics = [inputs.load_json(p) for p in files]
            if len(metrics) != 10 or {m["seed"] for m in metrics} != SEEDS:
                raise ValueError(f"Expected exactly ten paired seeds: {folder}")
            prediction_frames = []
            for path, metric in zip(files, metrics):
                if (
                    metric["signature"] != contract["signature"]
                    or metric["smoke"]
                    or metric["window"] != window
                    or metric["model"] != model
                ):
                    raise ValueError(f"Inconsistent saved fit: {path}")
                for name, expected in metric["artifacts_sha256"].items():
                    if inputs.file_hash(folder / name) != expected:
                        raise ValueError(f"Changed artifact: {folder / name}")
                if short == "XGB":
                    meta = inputs.load_json(folder / f"seed_{metric['seed']}_metadata.json")
                    if metric["n_features"] != 33 or len(meta["future_names"]) != 8:
                        raise ValueError("XGBoost must include all eight future weather regressors")
                frame = pd.read_csv(
                    folder / f"seed_{metric['seed']}_predictions.csv",
                    dtype={"hive_id": "string"},
                )
                if frame.duplicated(inputs.KEYS).any() or frame.ts_hour.nunique() != 98:
                    raise ValueError("Invalid test observation keys")

                # Recompute both oracle and saved HW errors for this seed.
                for prefix in ("", "baseline_"):
                    y = frame[prefix + "y_true"].to_numpy(float)
                    pred = frame[prefix + "y_pred"].to_numpy(float)
                    mse = np.mean((pred - y) ** 2)
                    np.testing.assert_allclose(
                        [mse, np.sqrt(mse)],
                        [metric[prefix + "mse"], metric[prefix + "rmse"]],
                        rtol=1e-7,
                        atol=1e-10,
                    )
                provenance[path.relative_to(root).as_posix()] = inputs.file_hash(path)
                prediction_frames.append(frame)

            dm_result, grouped = oracle_dm(prediction_frames, root)
            grouped.insert(0, "model", model)
            grouped.insert(0, "window", window)
            grouped_losses.append(grouped)
            # Average the ten RMSEs, not predictions or MSEs before taking a root.
            baseline = float(np.mean([m["baseline_rmse"] for m in metrics]))
            oracle = float(np.mean([m["rmse"] for m in metrics]))
            reports.append(
                dict(
                    window=window,
                    model=model,
                    model_short=short,
                    n_seeds=10,
                    baseline_rmse_mean=baseline,
                    oracle_rmse_mean=oracle,
                    rmse_reduction_pct=100 * (1 - oracle / baseline),
                    source_directory=folder.relative_to(root).as_posix(),
                    **dm_result,
                )
            )
            provenance[contract_path.relative_to(root).as_posix()] = inputs.file_hash(contract_path)
    for path in (root / "07_Statistical_Tests/01_Diebold_Mariano.py", Path(__file__).resolve()):
        # The exporter itself can be staged elsewhere during verification.
        name = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
        provenance[name] = inputs.file_hash(path)
    return pd.DataFrame(reports), provenance, pd.concat(grouped_losses, ignore_index=True)


def latex_table(frame):
    """Format the comparison as LaTeX; rounding is for display only."""
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"\textbf{Window} & \textbf{Model} & $\overline{\mathrm{RMSE}}^{\mathit{HW}}$ & "
        r"$\overline{\mathrm{RMSE}}^{\mathrm{O}}$ & \textbf{$\Delta$RMSE (\%)} & DM & $p$-value \\",
        r"\midrule",
    ]
    for index, window in enumerate(WINDOWS):
        if index:
            lines.append(r"\addlinespace")
        for number, row in enumerate(frame.loc[frame.window.eq(window)].itertuples(index=False)):
            title = window.title() if number == 0 else ""
            p_text = ("$<0.0001$" if row.p_value_two_sided < 0.0001 else
                      f"{row.p_value_two_sided:.4f}" if row.p_value_two_sided < 0.001 else
                      f"{row.p_value_two_sided:.3f}")
            lines.append(
                f"{title} & {row.model_short} & {row.baseline_rmse_mean:.4f} & "
                f"{row.oracle_rmse_mean:.4f} & ${row.rmse_reduction_pct:+.2f}$ & "
                f"{row.dm_stat:.3f} & {p_text} " + r"\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\label{tab:oracle_weather_results}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main():
    """Validate saved results, then export unless --check-only was requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    # All validation must succeed before any existing report is replaced.
    root = args.root.resolve()
    frame, provenance, grouped_losses = collect(root)
    print(frame.drop(columns="source_directory").to_string(index=False))
    if args.check_only:
        print("Verified 90 current fits and recalculated per-seed errors. Nothing written.")
        return
    output = args.output_dir or root / "11_Oracle_Weather/current_results"
    output.mkdir(parents=True, exist_ok=True)
    import run_oracle_weather as io

    # The .tex and .txt files contain exactly the same table.
    io.write_csv(output / "oracle_summary.csv", frame)
    io.write_csv(output / "oracle_dm_grouped_losses.csv", grouped_losses)
    text = latex_table(frame)
    for suffix in ("tex", "txt"):
        path = output / f"table_oracle_weather_results.{suffix}"
        temporary = path.with_suffix(".tmp." + suffix)
        temporary.write_text(text, encoding="utf-8")
        io.replace_file(temporary, path)
    io.write_json(
        output / "report_provenance.json",
        dict(
            included_models={
                "XGB": "eight future regressors",
                "TE": "five summaries",
                "TFT": "five summaries",
            },
            n_fits=90,
            source_sha256=provenance,
            percentage="100 * (1 - mean_seed_RMSE_oracle / mean_seed_RMSE_HW)",
            dm="Main DM implementation; seed-mean squared losses, then hive means by origin; HW minus oracle; Bartlett M=floor(sqrt(T)); two-sided normal inference.",
        ),
    )
    print(f"Current oracle table and summary saved in: {output.resolve()}")


if __name__ == "__main__":
    main()
