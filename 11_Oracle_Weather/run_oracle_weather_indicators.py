"""Refit oracle XGBoost with all eight future weather regressors (33 total).

The original H+W settings and ten seeds are reused without a new grid search.
TE/TFT and the completed five-summary oracle results are not modified.
Run this file directly: it creates/verifies the extended dataset first.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENT = "fixed_hw_oracle_indicators_v2"


def arguments():
    """Choose windows and run mode; defaults resume all ten seeds in each window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--window", choices=["all", "early", "mid", "late"], default="all")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Two seeds, 256 fitting rows, two trees; NOT research results",
    )
    parser.add_argument("--reports-only", action="store_true")
    return parser.parse_args()


def scores(y, prediction):
    """Compute test errors from predictions in kg, before any seed averaging."""
    error = np.asarray(prediction, float) - np.asarray(y, float)
    if not np.isfinite(error).all():
        raise ValueError("Non-finite targets or predictions")
    denominator = np.sum((y - np.mean(y)) ** 2)
    if denominator <= 0:
        raise ValueError("Constant test target")
    mse = float(np.mean(error**2))
    return dict(
        mse=mse,
        rmse=float(np.sqrt(mse)),
        mae=float(np.mean(np.abs(error))),
        r2=float(1 - np.sum(error**2) / denominator),
    )


def verify_contract(contract):
    """Validate exact input hashes and the recorded history of code-only edits."""
    inputs.verify_hashes(contract["source_sha256"])
    inputs.source_history.verify_code(contract["code_sha256"])


def make_contract(root, dataset, setup, reference_files, smoke):
    """Record the 33 predictors, inherited settings and files behind a fit."""
    manifest = inputs.load_json(dataset / "manifest.json")
    sources = dict(manifest["source_sha256"], **manifest["output_sha256"])
    for path in [dataset / "manifest.json", *map(Path, setup["source_files"]), *reference_files]:
        sources[str(path.resolve())] = inputs.file_hash(path)
    modules = [
        Path(__file__),
        Path(builder.__file__),
        Path(inputs.__file__),
        Path(inputs.data.__file__),
        Path(inputs.cfg.__file__),
        Path(models.__file__),
        Path(models.sequential.__file__),
        Path(models.baseline_tft.__file__),
        Path(io.__file__),
    ]
    body = dict(
        experiment=EXPERIMENT,
        python_version=platform.python_version(),
        source_hash_format="raw-sha256",
        smoke=smoke,
        setup=setup,
        features=setup["feature_names"] + builder.FUTURE + builder.INDICATORS,
        seeds=list(inputs.SEEDS),
        source_sha256=sources,
        code_sha256={str(p.resolve()): inputs.file_hash(p) for p in modules},
        versions={
            p: importlib.metadata.version(p) for p in ["xgboost", "numpy", "pandas", "scikit-learn"]
        },
        final_fit="128 train + 128 validation" if smoke else "train+validation",
        tree_policy="2 smoke trees" if smoke else "saved H+W n_estimators",
        hyperparameter_search=False,
        new_early_stopping=False,
    )
    body = inputs.source_history.portable_paths(body, root)
    signature = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return dict(signature=signature, **body)


def completed(folder, seed, contract):
    """Return true only for a complete seed fit with matching settings/artifacts."""
    path = folder / f"seed_{seed}_metrics.json"
    if not path.exists():
        return False
    metric = inputs.load_json(path)
    if metric["signature"] != contract["signature"] or metric["seed"] != seed:
        raise ValueError("Saved fit settings changed; use a new output directory")
    inputs.verify_hashes(
        {str(folder / name): value for name, value in metric["artifacts_sha256"].items()},
        root=folder,
    )
    return True


def prepare_output(output, smoke):
    """Protect existing results from mixing experiments or smoke/production modes."""
    marker = output / "run_mode.json"
    mode = dict(experiment=EXPERIMENT, smoke=smoke)
    if output.exists() and any(output.iterdir()):
        if not marker.exists() or inputs.load_json(marker) != mode:
            raise ValueError("Refusing to mix old oracle, production, or smoke results")
    output.mkdir(parents=True, exist_ok=True)
    io.write_json(marker, mode)


def fit_one(parts, setup, contract, reference, folder, seed, smoke):
    """Refit XGB on train+validation and compare with the saved paired HW forecast."""
    verify_contract(contract)
    if completed(folder, seed, contract):
        print(f"SKIP {setup['window']}/XGB/seed={seed}", flush=True)
        return
    names = contract["features"]
    limit = 128 if smoke else None
    fit = pd.concat([frame.iloc[:limit] for frame in parts[:2]], ignore_index=True)
    test = parts[2]
    y = test[inputs.cfg.TARGET_COL].to_numpy(float)
    baseline = inputs.check_baseline(test, y, reference)
    print(f"FIT {setup['window']}/XGB/seed={seed} | 33 predictors", flush=True)
    start = time.perf_counter()
    # All 33 predictors enter a fresh model with the saved HW hyperparameters.
    model = models.fit_xgb(
        fit[names], fit[inputs.cfg.TARGET_COL].to_numpy(float), setup, seed, smoke
    )
    prediction = model.predict(test[names])
    stem = f"seed_{seed}"
    checkpoint = folder / f"{stem}.ubj"
    temporary = folder / f"{stem}.tmp.ubj"
    model.save_model(temporary)
    io.replace_file(temporary, checkpoint)
    reloaded = models.XGBRegressor()
    reloaded.load_model(checkpoint)
    np.testing.assert_allclose(prediction, reloaded.predict(test[names]), rtol=1e-6, atol=1e-6)
    # Store the paired forecasts, so reports and tests need no further estimation.
    result = test[inputs.KEYS + ["date", "hour", "latitude", "longitude"]].copy()
    result["window"], result["model"], result["seed"] = setup["window"], "XGBoost", seed
    result["feature_block"] = "HIVE_PLUS_WEATHER_ORACLE_INDICATORS"
    result["y_true"], result["y_pred"] = y, prediction
    result["error"] = result.y_pred - result.y_true
    result["abs_error"], result["squared_error"] = result.error.abs(), result.error**2
    result["baseline_y_true"] = baseline.y_true.to_numpy()
    result["baseline_y_pred"] = baseline.y_pred.to_numpy()
    result["baseline_squared_error"] = (result.baseline_y_pred - result.baseline_y_true) ** 2
    metric = dict(
        window=setup["window"],
        model="XGBoost",
        seed=seed,
        smoke=smoke,
        signature=contract["signature"],
        n_final_fit=len(fit),
        n_test=len(test),
        n_features=len(names),
        n_estimators=int(model.n_estimators),
        n_date_hour_groups=98,
        fit_seconds=time.perf_counter() - start,
        **scores(y, prediction),
        **{
            "baseline_" + k: v
            for k, v in scores(baseline.y_true.to_numpy(), baseline.y_pred.to_numpy()).items()
        },
    )
    metric["mse_reduction_pct"] = 100 * (1 - metric["mse"] / metric["baseline_mse"])
    io.write_csv(folder / f"{stem}_predictions.csv", result)
    io.write_json(
        folder / f"{stem}_metadata.json",
        dict(
            experiment=EXPERIMENT,
            feature_names=names,
            future_names=builder.FUTURE + builder.INDICATORS,
            setup=setup,
            seed=seed,
            fresh_initialization=True,
            hyperparameter_search=False,
            new_early_stopping=False,
            effective_xgb_params=models.xgb_parameters(setup, seed, smoke),
        ),
    )
    artifacts = [checkpoint, folder / f"{stem}_predictions.csv", folder / f"{stem}_metadata.json"]
    metric["artifacts_sha256"] = {p.name: inputs.file_hash(p) for p in artifacts}
    verify_contract(contract)
    # The metrics file is the completion marker, written after all other artifacts.
    io.write_json(folder / f"{stem}_metrics.json", metric)
    print(
        f"  RMSE={metric['rmse']:.4f}; baseline={metric['baseline_rmse']:.4f}; "
        f"MSE reduction={metric['mse_reduction_pct']:+.2f}%",
        flush=True,
    )


def summarize(output):
    """Rebuild XGB-only CSV summaries from completed, verified seed fits."""
    records, predictions = [], []
    for path in sorted(output.glob("*/XGB/seed_*_metrics.json")):
        metric = inputs.load_json(path)
        contract = inputs.load_json(path.parent / "run_contract.json")
        verify_contract(contract)
        completed(path.parent, metric["seed"], contract)
        records.append({k: v for k, v in metric.items() if k != "artifacts_sha256"})
        predictions.append(
            pd.read_csv(
                path.parent / f"seed_{metric['seed']}_predictions.csv", dtype={"hive_id": "string"}
            )
        )
    if not records:
        raise ValueError("No completed fits to summarize")
    runs = pd.DataFrame(records)
    if runs.duplicated(["window", "seed"]).any() or not set(runs.seed).issubset(inputs.SEEDS):
        raise ValueError("Duplicate or unexpected seed fits")
    summary = runs.groupby(["window", "model", "smoke"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        mse_mean=("mse", "mean"),
        mse_sd=("mse", "std"),
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
        mae_sd=("mae", "std"),
        r2_mean=("r2", "mean"),
        r2_sd=("r2", "std"),
        baseline_mse_mean=("baseline_mse", "mean"),
        baseline_rmse_mean=("baseline_rmse", "mean"),
    )
    summary["mse_reduction_pct"] = 100 * (1 - summary.mse_mean / summary.baseline_mse_mean)
    summary["complete_ten_seed_production"] = summary.n_seeds.eq(10) & ~summary.smoke
    tables = {
        "seed_metrics.csv": runs,
        "seed_predictions.csv": pd.concat(predictions, ignore_index=True),
        "oracle_summary.csv": summary,
    }
    locked = []
    for name, frame in tables.items():
        try:
            io.write_csv(output / name, frame)
        except PermissionError:
            locked.append(name)
            print(
                f"Report locked: {name}. Fits are saved. Close the file and rerun --reports-only.",
                flush=True,
            )
    io.write_json(output / "report_export_status.json", dict(current=not locked, locked=locked))
    print(summary.to_string(index=False), flush=True)


def prepare_cases(root, window_selection, smoke):
    """Check the 33 predictors and all paired HW forecasts before fitting XGB."""
    # The standalone builder checks/reuses saved inputs or creates missing datasets.
    builder.create_datasets(root)
    original_folder, _ = inputs.verify_dataset(root)
    dataset, dataset_contract = inputs.verify_indicator_dataset(root)
    references, reference_files = inputs.baseline_predictions(root, ["XGB"])
    windows = list(inputs.cfg.WINDOWS) if window_selection == "all" else [window_selection]
    cases = []
    for window in windows:
        setup = inputs.saved_setup(root, window, "XGB")
        names = setup["feature_names"] + builder.FUTURE + builder.INDICATORS
        if len(names) != 33 or set(names) != set(dataset_contract["oracle_features"]):
            raise ValueError("Changed XGBoost feature contract")
        parts = []
        for split in builder.SPLITS:
            frame = builder.read_panel(dataset / window / f"tabular_{split}.csv")
            old = builder.read_panel(original_folder / window / f"tabular_{split}.csv")
            pd.testing.assert_frame_equal(frame[old.columns], old, check_exact=True)
            parts.append(frame)
        for seed in inputs.SEEDS:
            inputs.check_baseline(
                parts[2],
                parts[2][inputs.cfg.TARGET_COL].to_numpy(float),
                references[window, "XGBoost", seed],
            )
        contract = make_contract(root, dataset, setup, reference_files, smoke)
        cases.append((parts, setup, contract))
        print(
            f"Verified {window}: {len(parts[2]):,} test rows, 98 origins; "
            f"saved trees={setup['selected_params']['n_estimators']}; ten paired seeds.",
            flush=True,
        )
    return cases, references


def main():
    """Read settings, optionally rebuild reports, then validate and resume fitting."""
    args = arguments()
    root = args.root.resolve()
    sys.path[:0] = [
        str(root / "06_Models"),
        str(root / "11_Oracle_Weather"),
    ]
    global inputs, models, builder, io
    import oracle_data as inputs
    import oracle_models as models
    builder = inputs.dataset_builder(root)
    import run_oracle_weather as io

    if inputs.cfg.ROOT.resolve() != root:
        raise ValueError("Wrong cached root. Restart the Python kernel.")
    output = (
        args.output_dir
        or root
        / "11_Oracle_Weather"
        / ("smoke_results_indicators" if args.smoke else "results_indicators")
    ).resolve()
    mode = dict(experiment=EXPERIMENT, smoke=args.smoke)
    if args.reports_only:
        if inputs.load_json(output / "run_mode.json") != mode:
            raise ValueError("Wrong results mode")
        summarize(output)
        return
    print("Oracle XGBoost: 25 original H+W + 5 future summaries + 3 future indicators.", flush=True)
    if args.smoke:
        print("SMOKE ONLY: shortened fits; scores are NOT research results.", flush=True)

    cases, references = prepare_cases(root, args.window, args.smoke)
    # No estimation occurs until every requested window passes these checks.
    if args.validate_only:
        print("Preflight passed. No models trained; extended dataset is ready.")
        return
    prepare_output(output, args.smoke)
    seeds = (42, 0) if args.smoke else inputs.SEEDS
    for parts, setup, contract in cases:
        folder = output / setup["window"] / "XGB"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "run_contract.json"
        # Preserve saved fits only for verified, equivalent source revisions.
        contract = inputs.source_history.reuse_saved_contract(contract, path)
        if path.exists() and inputs.load_json(path)["signature"] != contract["signature"]:
            raise ValueError("Saved contract changed; use a new output directory")
        io.write_json(path, contract)
        for seed in seeds:
            fit_one(
                parts,
                setup,
                contract,
                references[setup["window"], "XGBoost", seed],
                folder,
                seed,
                args.smoke,
            )
    summarize(output)
    print(f"Saved indicator-oracle outputs in: {output}")


if __name__ == "__main__":
    main()
