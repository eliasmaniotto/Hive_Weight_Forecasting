"""Ten-seed grouped permutation importance with architecture held fixed.

Compare Transformer Encoder, XGBoost, and Temporal Fusion Transformer across
Early, Mid, and Late, separately for H and H+W. All three architectures run by
default; --model selects just one. Five permutations per seed produce 50 values per
group. The script loads saved final fits where available and reconstructs
missing legacy fits using the already selected hyperparameters, with no new
tuning. Every fit must reproduce its saved test forecast before interpretation.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06_Models"))
sys.path.insert(0, str(ROOT / "10_Feature_Importance"))

import model_config as cfg
import model_data as data
import model_outputs as artifacts
import model_multiseed as multiseed
import sequential_models as neural
import permutation_helpers as pi


MODELS = ("TransformerEncoder", "XGBoost", "TemporalFusionTransformer")
DEFAULT_MODELS = MODELS
BLOCKS = ("HIVE_CORE", "HIVE_PLUS_WEATHER")
SEEDS = tuple(range(9)) + (42,)
KEYS = [cfg.HIVE_COL, cfg.TIME_COL, "hour"]
SAVED_PREDICTIONS = (
    ROOT / "06_Models" / "results" / "seed_predictions.csv"
)
TFT_PREDICTIONS = ROOT / "06_Models" / "results/tft" / "seed_predictions.csv"
TFT_RESULTS = ROOT / "06_Models" / "results/tft"
DEFAULT_OUTPUT = ROOT / "10_Feature_Importance" / "fixed_model_permutation_ten_seed"
PRIOR_MODEL_CACHE = (
    ROOT / "10_Feature_Importance" / "grouped_permutation_multiseed"
    / "fitted_seed_models"
)
COLORS = {"early": "#1F4E79", "mid": "#528472", "late": "#C49A2C"}


def reference_predictions(models) -> dict[tuple[str, str, str, int], pd.DataFrame]:
    """Read the ten-seed forecasts needed for baseline verification."""
    wanted = ["window", "model", "feature_block", "seed", *KEYS, "y_true", "y_pred"]
    pieces = []
    sources = [(SAVED_PREDICTIONS, set(models) - {"TemporalFusionTransformer"})]
    if "TemporalFusionTransformer" in models:
        sources.append((TFT_PREDICTIONS, {"TemporalFusionTransformer"}))
    for path, source_models in sources:
        if not source_models:
            continue
        for chunk in pd.read_csv(path, usecols=wanted, chunksize=200_000):
            keep = (
                chunk["seed"].isin(SEEDS)
                & chunk["model"].isin(source_models)
                & chunk["feature_block"].isin(BLOCKS)
                & chunk["window"].isin(cfg.WINDOWS)
            )
            if keep.any():
                pieces.append(chunk.loc[keep].copy())
    if not pieces:
        raise RuntimeError("No saved ten-seed forecasts were found.")
    saved = pd.concat(pieces, ignore_index=True)
    saved[cfg.HIVE_COL] = saved[cfg.HIVE_COL].astype("string").str.strip()
    saved[cfg.TIME_COL] = pd.to_datetime(saved[cfg.TIME_COL])
    result = {}
    for key, frame in saved.groupby(["window", "model", "feature_block", "seed"]):
        if frame.duplicated(KEYS).any():
            raise RuntimeError(f"Duplicate saved forecast rows for {key}.")
        result[key] = frame[KEYS + ["y_true", "y_pred"]].copy()
    return result


def fitted_model(
    window_id, window, model_name, block, seed, device, output,
    metadata, feature_names, periods, sequence_definitions, reference,
):
    """Reuse a final fit, or repeat only a missing final fit without tuning."""
    if model_name == "TemporalFusionTransformer":
        import tft_model as tft

        checkpoint = TFT_RESULTS / window / block / f"seed_{seed}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing TFT final checkpoint: {checkpoint}")
        model, scalers, saved = tft.load_checkpoint(checkpoint, device)
        expected = {
            "window": window, "feature_block": block, "seed": seed,
            "model": model_name, "target": cfg.TARGET_COL,
            "temporal_names": feature_names[:-2],
            "static_names": feature_names[-2:],
            "signature": metadata["signature"],
        }
        for key, value in expected.items():
            if saved.get(key) != value:
                raise RuntimeError(f"TFT checkpoint {checkpoint} changed {key}.")
        return model, scalers
    if seed == 42:
        folders = [multiseed.result_dir(model_name, window)]
    else:
        folders = [
            output / "fitted_seed_models" / f"seed_{seed}" / window,
            PRIOR_MODEL_CACHE / f"seed_{seed}" / window,
        ]
    for folder in folders:
        try:
            model, fitted_metadata = artifacts.load_model(
                folder, window_id, window, model_name, block, device=device
            )
        except FileNotFoundError:
            continue
        if fitted_metadata["feature_names"] != feature_names:
            raise RuntimeError(f"Cached feature order changed for {window}/{model_name}/{block}/seed={seed}.")
        if fitted_metadata["best_params"] != metadata["best_params"]:
            raise RuntimeError(f"Cached hyperparameters changed for {window}/{model_name}/{block}/seed={seed}.")
        return model, None

    if seed == 42:
        raise FileNotFoundError(f"Missing original final fit: {window}/{model_name}/{block}.")
    multiseed.set_all_seeds(seed)
    train, valid, test = periods
    if model_name == "XGBoost":
        result = multiseed.fit_tree_final(
            model_name, train, valid, test, feature_names, metadata, seed
        )
        family = "tabular"
    else:
        result = multiseed.fit_sequential_final(
            model_name, train, valid, test, block, sequence_definitions,
            metadata, seed, device,
        )
        family = "sequential"
    verify_baseline(
        result.test_rows, np.asarray(result.y_test), np.asarray(result.p_test),
        reference, f"{window}/{model_name}/{block}/seed={seed}",
    )
    folder = folders[0]
    artifacts.save_model(
        folder, family, window_id, window, model_name, block,
        feature_names, result,
    )
    del result
    model, _ = artifacts.load_model(
        folder, window_id, window, model_name, block, device=device
    )
    print(f"    fitted missing final checkpoint for seed={seed}", flush=True)
    return model, None


def test_inputs(model_name: str, block: str, test: pd.DataFrame):
    """Recreate only the test representation used by the original model."""
    if model_name == "XGBoost":
        names = list(data.tabular_features()["blocks"][block])
        pi.validate_groups(block, names)
        rows, x, y = data.prepare_tabular(test, names)
        return rows.reset_index(drop=True), x.reset_index(drop=True), y.to_numpy(float), names

    definitions = data.sequential_features()
    names = data.sequence_variables(block, definitions)
    static_names = list(definitions["static"])
    pi.validate_groups(block, names + static_names, sequential=True)
    rows, temporal, static, y, actual_names = data.prepare_sequences(
        test, block, definitions
    )
    if actual_names != names:
        raise RuntimeError(f"Sequential channel order changed for {block}.")
    return rows, (temporal, static), y.astype(float), names + static_names


def baseline(model_name: str, model, x, device, scalers=None):
    """Predict using the scalers stored on the saved sequential model."""
    if model_name == "XGBoost":
        prediction = pi.predict_tabular(model_name, model, x, device)
        return prediction, x
    temporal, static = x
    if model_name == "TemporalFusionTransformer":
        import tft_model as tft

        return tft.predict_original(model, temporal, static, scalers, device), x
    scaled_temporal = data.scale_sequences(model.temporal_scaler, temporal)
    scaled_static = model.static_scaler.transform(static).astype("float32")
    prediction = pi.predict_sequence_scaled(
        model, scaled_temporal, scaled_static, device
    )
    return prediction, (scaled_temporal, scaled_static)


def verify_baseline(rows, y, prediction, saved, label: str) -> float:
    """Require the same test keys, targets, and predictions as the saved run."""
    current = rows[KEYS].copy()
    current[cfg.HIVE_COL] = current[cfg.HIVE_COL].astype("string").str.strip()
    current[cfg.TIME_COL] = pd.to_datetime(current[cfg.TIME_COL])
    if current.duplicated(KEYS).any():
        raise RuntimeError(f"Duplicate rebuilt test rows for {label}.")
    current["actual"] = y
    current["fitted"] = prediction
    matched = current.merge(saved, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if len(matched) != len(current) or not matched["_merge"].eq("both").all():
        raise RuntimeError(f"Saved and rebuilt test rows differ for {label}.")
    if not np.allclose(matched["actual"], matched["y_true"], rtol=0, atol=1e-6):
        raise RuntimeError(f"Saved and rebuilt targets differ for {label}.")
    mse = float(np.mean((matched["actual"] - matched["fitted"]) ** 2))
    saved_mse = float(np.mean((matched["y_true"] - matched["y_pred"]) ** 2))
    max_diff = float(np.max(np.abs(matched["fitted"] - matched["y_pred"])))
    if max_diff > 0.005 or abs(mse - saved_mse) / saved_mse > 0.001:
        raise RuntimeError(
            f"Baseline predictions do not reproduce {label}: "
            f"max difference={max_diff:.6g}; MSE={mse:.6g}, saved={saved_mse:.6g}."
        )
    return mse


def permuted_prediction(model_name: str, model, x, block: str, group: str, donors, device, scalers=None):
    """Move a related set of columns or entire 25-hour channels together."""
    if model_name == "XGBoost":
        changed = x.copy()
        columns = pi.TABULAR_GROUPS[group]
        changed.loc[:, columns] = x.iloc[donors][columns].to_numpy()
        return pi.predict_tabular(model_name, model, changed, device)

    temporal, static = x
    changed_temporal = temporal.copy()
    changed_static = static.copy()
    definitions = data.sequential_features()
    temporal_names = data.sequence_variables(block, definitions)
    static_names = definitions["static"]
    group_definition = pi.SEQUENCE_GROUPS[group]
    channel_indices = [temporal_names.index(name) for name in group_definition.get("temporal", [])]
    static_indices = [static_names.index(name) for name in group_definition.get("static", [])]
    if channel_indices:
        changed_temporal[:, :, channel_indices] = temporal[donors][:, :, channel_indices]
    if static_indices:
        changed_static[:, static_indices] = static[donors][:, static_indices]
    if model_name == "TemporalFusionTransformer":
        import tft_model as tft

        return tft.predict_original(model, changed_temporal, changed_static, scalers, device)
    return pi.predict_sequence_scaled(model, changed_temporal, changed_static, device)


def seed_complete(records, window, model_name, block, seed, draws):
    """Resume only complete seed-level calculations."""
    if not records:
        return False
    frame = pd.DataFrame(records)
    matching = frame[
        frame["window"].eq(window)
        & frame["model"].eq(model_name)
        & frame["information_set"].eq(block)
        & frame["model_seed"].eq(seed)
    ]
    if matching.empty:
        return False
    groups = set(pi.groups_for(block))
    counts = matching.groupby("feature_group")["repetition"].nunique()
    expected = len(groups) * draws
    if len(matching) != expected or set(counts.index) != groups or not counts.eq(draws).all():
        raise RuntimeError(
            f"Incomplete checkpoint for {window}/{model_name}/{block}/seed={seed}. "
            "Use another output directory or inspect the saved repetitions."
        )
    return True


def run_case(window_id, window, bounds, model_name, block, saved, draws, device, output, records):
    periods = (
        data.load_tabular_periods(window_id, window, bounds)
        if model_name == "XGBoost"
        else data.load_sequence_periods(window_id, window, bounds)
    )
    sequence_definitions = data.sequential_features() if model_name != "XGBoost" else None
    rows, x, y, names = test_inputs(model_name, block, periods[2])
    if model_name == "TemporalFusionTransformer":
        contract_path = TFT_RESULTS / window / block / "run_contract.json"
        metadata = json.loads(contract_path.read_text(encoding="utf-8"))
        contract_names = metadata["temporal_names"] + metadata["static_names"]
        if contract_names != names:
            raise RuntimeError(f"TFT feature contract changed for {window}/{block}.")
    else:
        metadata = multiseed.model_metadata(model_name, window_id, window, block)
        if metadata["feature_names"] != names:
            raise RuntimeError(f"Saved feature order changed for {window}/{model_name}/{block}.")
    model_id = MODELS.index(model_name)
    block_id = BLOCKS.index(block)
    for seed in SEEDS:
        if seed_complete(records, window, model_name, block, seed, draws):
            print(f"SKIP {window}/{model_name}/{block}/seed={seed}: complete", flush=True)
            continue
        neural.clear_memory(device)
        model, scalers = fitted_model(
            window_id, window, model_name, block, seed, device, output,
            metadata, names, periods, sequence_definitions,
            saved[(window, model_name, block, seed)],
        )
        prediction, model_x = baseline(model_name, model, x, device, scalers)
        label = f"{window}/{model_name}/{block}/seed={seed}"
        mse = verify_baseline(rows, y, prediction, saved[(window, model_name, block, seed)], label)
        print(f"{label} baseline MSE={mse:.6f}", flush=True)
        for group_id, group in enumerate(pi.groups_for(block)):
            scheme = "same_hour" if group == "Geography" else "within_hive_hour"
            for repetition in range(1, draws + 1):
                draw_seed = (
                    cfg.RANDOM_STATE + (seed + 1) * 10_000_000
                    + window_id * 1_000_000 + model_id * 100_000
                    + block_id * 10_000 + group_id * 100 + repetition
                )
                donors, movable = pi.donor_order(rows, scheme, draw_seed)
                if not movable.any():
                    raise RuntimeError(f"No exchangeable test observations for {window}/{group}.")
                changed = permuted_prediction(
                    model_name, model, model_x, block, group, donors, device, scalers
                )
                changed_mse = float(np.mean((y - changed) ** 2))
                records.append({
                    "window": window,
                    "model": model_name,
                    "information_set": block,
                    "model_seed": seed,
                    "feature_group": group,
                    "scheme": scheme,
                    "repetition": repetition,
                    "baseline_mse": mse,
                    "permuted_mse": changed_mse,
                    "importance_pct": 100 * (changed_mse / mse - 1),
                    "n_observations": len(rows),
                    "n_hives": rows[cfg.HIVE_COL].nunique(),
                    "movable_share": float(movable.mean()),
                })
        pd.DataFrame(records).to_csv(
            output / "fixed_model_permutation_repetitions.csv", index=False
        )
        del model, scalers, prediction, model_x
        neural.clear_memory(device)
        gc.collect()
    return records


def summarize(repetitions: pd.DataFrame, draws: int):
    """Average permutations within seed, then estimate between-seed variation."""
    keys = ["model", "information_set", "window", "feature_group", "scheme"]
    by_seed = repetitions.groupby(keys + ["model_seed"], as_index=False).agg(
        baseline_mse=("baseline_mse", "first"),
        permuted_mse_mean=("permuted_mse", "mean"),
        importance_pct_mean=("importance_pct", "mean"),
        importance_pct_permutation_sd=("importance_pct", "std"),
        n_permutations=("importance_pct", "size"),
        n_observations=("n_observations", "first"),
        n_hives=("n_hives", "first"),
    )
    summary = by_seed.groupby(keys, as_index=False).agg(
        baseline_mse=("baseline_mse", "mean"),
        baseline_mse_seed_sd=("baseline_mse", "std"),
        permuted_mse_mean=("permuted_mse_mean", "mean"),
        importance_pct_mean=("importance_pct_mean", "mean"),
        importance_pct_seed_sd=("importance_pct_mean", "std"),
        n_seeds=("model_seed", "nunique"),
        n_observations=("n_observations", "first"),
        n_hives=("n_hives", "first"),
    )
    pooled = repetitions.groupby(keys, as_index=False).agg(
        n_permutations=("importance_pct", "size"),
        movable_share=("movable_share", "mean"),
    )
    summary = summary.merge(pooled, on=keys, validate="one_to_one")
    if not summary["n_seeds"].eq(len(SEEDS)).all():
        raise RuntimeError("At least one feature group is missing a fitted model seed.")
    if not summary["n_permutations"].eq(len(SEEDS) * draws).all():
        raise RuntimeError("At least one feature group is missing permutation draws.")
    return summary, by_seed


def plot_groups(frame, groups, figsize, legend_bottom, output_path):
    """Draw the same three-window comparison for any list of feature groups."""
    width = 0.24
    positions = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=figsize)
    for offset, window in enumerate(cfg.WINDOWS):
        part = frame[frame["window"].eq(window)].set_index("feature_group")
        if not set(groups).issubset(part.index):
            continue
        part = part.loc[groups]
        ax.barh(
            positions + (offset - 1) * width,
            part["importance_pct_mean"],
            height=width * 0.94,
            xerr=part["importance_pct_seed_sd"],
            color=COLORS[window],
            label=window.capitalize(),
            error_kw={"elinewidth": 0.6, "capsize": 1.5},
        )
    ax.set_yticks(positions, groups)
    ax.invert_yaxis()
    ax.axvline(0, color="0.25", linewidth=0.8)
    ax.grid(axis="x", color="0.88", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Increase in test MSE (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, legend_bottom), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(output_path.with_suffix(".eps"), format="eps", bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_figures(summary: pd.DataFrame, output: Path):
    """Save optional all-group and weather-only plots for each architecture."""
    for model_name in MODELS:
        for block in BLOCKS:
            frame = summary[
                summary["model"].eq(model_name)
                & summary["information_set"].eq(block)
            ]
            if frame.empty:
                continue
            name = f"fixed_pi_{model_name.lower()}_{block.lower()}"
            plot_groups(
                frame, pi.groups_for(block),
                (8.1, 5.0 if block == "HIVE_CORE" else 6.4), -0.22, output / name,
            )
            if block == "HIVE_PLUS_WEATHER":
                detail_name = f"fixed_pi_weather_{model_name.lower()}"
                plot_groups(frame, pi.WEATHER_GROUPS, (7.4, 3.7), -0.35, output / detail_name)


def save_tables(summary: pd.DataFrame, output: Path):
    """Separate LaTeX tables keep the architecture fixed across windows."""
    for model_name in MODELS:
        for block in BLOCKS:
            frame = summary[
                summary["model"].eq(model_name)
                & summary["information_set"].eq(block)
            ]
            if frame.empty:
                continue
            lines = [
                r"\begin{table}[H]",
                r"\centering\small",
                r"\begin{tabular}{@{}lrrr@{}}",
                r"\toprule",
                r"\textbf{Feature group} & \textbf{Early} & \textbf{Mid} & \textbf{Late} \\",
                r"\midrule",
            ]
            for group in pi.groups_for(block):
                cells = []
                for window in cfg.WINDOWS:
                    row = frame[
                        frame["window"].eq(window)
                        & frame["feature_group"].eq(group)
                    ]
                    if row.empty:
                        cells.append("---")
                    else:
                        value = row.iloc[0]
                        cells.append(
                            f"{value['importance_pct_mean']:.2f} "
                            f"({value['importance_pct_seed_sd']:.2f})"
                        )
                lines.append(f"{group} & {' & '.join(cells)} " + r"\\")
            name = pi.display_model_name(model_name)
            set_name = "H" if block == "HIVE_CORE" else "H+W"
            lines += [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
            ]
            filename = f"table_fixed_pi_{model_name.lower()}_{block.lower()}.tex"
            (output / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_arguments(argv=None):
    """Choose models, windows and output location without starting the analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--window", choices=("all", *cfg.WINDOWS), default="all")
    parser.add_argument(
        "--model", choices=("all", *MODELS), default="all",
        help="Run all three fixed architectures (default), or only the selected model.",
    )
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--diagnostic-exports", action="store_true",
        help="Also create the optional per-set plots and legacy tables. "
             "Use 08_export_permutation_tables.py for the manuscript tables.",
    )
    args = parser.parse_args(argv)
    if args.repetitions < 1 or args.repetitions > 90:
        parser.error("--repetitions must be between 1 and 90.")
    return args


def check_saved_inputs(windows, selected_models, saved):
    """Require all reference forecasts and original model artifacts up front."""
    for window_id, window, _ in windows:
        for model_name in selected_models:
            for block in BLOCKS:
                missing_seeds = [
                    seed for seed in SEEDS
                    if (window, model_name, block, seed) not in saved
                ]
                if missing_seeds:
                    raise RuntimeError(
                        f"Missing saved forecasts for {window}/{model_name}/{block}: "
                        f"seeds={missing_seeds}."
                    )
                if model_name == "TemporalFusionTransformer":
                    for seed in SEEDS:
                        artifact = TFT_RESULTS / window / block / f"seed_{seed}.pt"
                        if not artifact.exists():
                            raise FileNotFoundError(f"Missing fitted model: {artifact}")
                else:
                    metadata = multiseed.model_metadata(model_name, window_id, window, block)
                    artifact = Path(metadata["metadata_file"]).parent / metadata["model_file"]
                    if not artifact.exists():
                        raise FileNotFoundError(f"Missing fitted model: {artifact}")


def main(argv=None):
    args = parse_arguments(argv)
    selected_models = DEFAULT_MODELS if args.model == "all" else (args.model,)
    output = args.output_dir or (
        ROOT / "10_Feature_Importance" / "fixed_model_permutation_tft"
        if selected_models == ("TemporalFusionTransformer",)
        else DEFAULT_OUTPUT
    )
    output.mkdir(parents=True, exist_ok=True)
    windows = cfg.select_windows(args.window)[0]
    saved = reference_predictions(selected_models)
    check_saved_inputs(windows, selected_models, saved)
    device = neural.setup_device(args.device)
    print(f"Fixed-model permutation importance: {', '.join(selected_models)}", flush=True)
    print(f"Windows: {', '.join(window for _, window, _ in windows)}", flush=True)
    print(f"Information sets: {', '.join(BLOCKS)}", flush=True)
    print(f"Seeds: {list(SEEDS)} | Permutations per seed: {args.repetitions}", flush=True)
    print(f"Outputs: {output}", flush=True)
    checkpoint = output / "fixed_model_permutation_repetitions.csv"
    records = pd.read_csv(checkpoint).to_dict("records") if checkpoint.exists() else []
    for window_id, window, bounds in windows:
        for model_name in selected_models:
            for block in BLOCKS:
                records = run_case(
                    window_id, window, bounds, model_name, block,
                    saved, args.repetitions, device, output, records,
                )
    summary, by_seed = summarize(pd.DataFrame(records), args.repetitions)
    by_seed.to_csv(output / "fixed_model_permutation_by_seed.csv", index=False)
    summary.to_csv(output / "fixed_model_permutation_summary.csv", index=False)
    if args.diagnostic_exports:
        save_figures(summary, output)
        save_tables(summary, output)
    print("Run 08_export_permutation_tables.py to format the manuscript tables.")
    print(f"Saved new fixed-model results in {output}")


if __name__ == "__main__":
    main()
