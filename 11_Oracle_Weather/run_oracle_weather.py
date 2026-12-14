"""Run or resume TE/TFT oracle weather with fixed saved H+W settings.

No hyperparameter search, new early stopping or baseline retraining. Production
uses all ten paired seeds. --smoke is deliberately shortened and saves elsewhere.

Run this file directly for TE and TFT, or select --model TE or --model TFT.
Use --reports-only to rebuild reports without training. Locked summary files
do not interrupt saved fits. XGB uses run_oracle_weather_indicators.py.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from uuid import uuid4


# Spyder controls. Command-line arguments take precedence.
WINDOW_SELECTION = "all"
MODEL_SELECTION = "all"
SEED_SELECTION = "all"
DEVICE = "auto"

REPORT_FILES = frozenset({"seed_metrics.csv", "seed_predictions.csv", "oracle_summary.csv"})


def arguments():
    """Read options; command-line values override the four Spyder controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--window", choices=["all", "early", "mid", "late"], default=WINDOW_SELECTION
    )
    parser.add_argument("--model", choices=["all", "TE", "TFT"], default=MODEL_SELECTION)
    parser.add_argument(
        "--seeds", default=SEED_SELECTION, help="all, or a comma-separated subset of 42,0,...,8"
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=DEVICE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Check all inputs and inherited settings without fitting",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Non-production test: 256 fitting rows, one epoch/two trees, seeds 42 and 0",
    )
    return parser.parse_args()


def replace_file(temporary, destination):
    """Retry atomic replacement when a viewer or sync service briefly locks a file."""
    for attempt in range(20):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def write_json(path, value):
    """Save metadata through a temporary file; reject non-finite JSON numbers."""
    temporary = path.with_name(path.stem + ".tmp.json")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    replace_file(temporary, path)


def write_csv(path, frame):
    """Save a CSV through a temporary file before replacing the destination."""
    temporary = path.with_name(path.stem + ".tmp.csv")
    frame.to_csv(temporary, index=False)
    replace_file(temporary, path)


def code_hash(path):
    """Hash source without Python-version-dependent AST serialization."""
    return inputs.source_history.source_digest(
        path.read_bytes(), runner_ast=path.resolve() == Path(__file__).resolve()
    )


def make_contract(root, dataset, setup, reference_files, names, static, tabular, smoke, device):
    """Record the exact inputs, settings, code and environment for this case."""
    window, short = setup["window"], setup["short"]
    sources = [dataset / "manifest.json", dataset / "feature_contract.json"]
    for split in ("train", "validation", "test"):
        sources += [
            root / "04_Model_Inputs" / window / f"sequential_{split}.csv",
            root / "04_Model_Inputs" / window / f"tabular_{split}.csv",
            dataset / window / f"tabular_{split}.csv",
            dataset / window / f"future_inputs_{split}.csv",
        ]
    reference_folder = "results/tft" if short == "TFT" else "results"
    reference_file = root / "06_Models" / reference_folder / "seed_predictions.csv"
    if reference_file not in reference_files:
        raise ValueError(f"Missing baseline prediction source for {short}")
    sources += [Path(p) for p in setup["source_files"]] + [reference_file]
    code = [
        Path(__file__),
        Path(inputs.__file__),
        Path(models.__file__),
        Path(cfg.__file__),
        Path(inputs.data.__file__),
        Path(sequential.__file__),
        Path(models.baseline_tft.__file__),
    ]
    body = {
        "experiment": "fixed_hw_oracle_v1",
        "python_version": platform.python_version(),
        "source_hash_format": "raw-sha256; runner=oracle-runner-source-v1",
        "smoke": smoke,
        "setup": setup,
        "source_sha256": {str(p.resolve()): inputs.file_hash(p) for p in sources},
        "code_sha256": {str(p.resolve()): code_hash(p) for p in code},
        "versions": {
            n: importlib.metadata.version(n)
            for n in [
                "torch",
                "pytorch-forecasting",
                "xgboost",
                "numpy",
                "pandas",
                "scikit-learn",
                "lightning",
            ]
        },
        "execution_device": "cpu" if short == "XGB" else str(device),
        "temporal_names": names,
        "static_names": static,
        "tabular_names": tabular,
        "future_names": inputs.FUTURE,
        "paired_seeds": list(inputs.SEEDS),
        "final_fit_data": (
            "first 128 train + first 128 validation rows" if smoke else "train+validation"
        ),
        "epoch_policy": (
            "one smoke epoch" if smoke else "reuse baseline best_epoch; no new early stopping"
        ),
        "xgb_round_policy": "two smoke trees" if smoke else "reuse selected baseline n_estimators",
        "scaling": "fit on final fitting sample only; never on test",
        "target": cfg.TARGET_COL,
        "horizon": 4,
        "lookback": 25,
        "comparison": "H+W plus realized t+1..t+4 weather versus saved H+W forecasts",
    }
    body = inputs.source_history.portable_paths(body, root)
    signature = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return dict(signature=signature, **body)


def verify_contract_files(contract):
    """Check unchanged data and exact or documented-equivalent source versions."""
    for path, expected in contract["source_sha256"].items():
        if inputs.file_hash(inputs.source_history.resolve_path(path)) != expected:
            raise RuntimeError(f"Source changed while running: {path}")
    inputs.source_history.verify_code(contract["code_sha256"], runner_path=__file__)


def prepare_output(output, root, smoke):
    """Keep production, smoke tests and unrelated outputs in separate folders."""
    output, root = output.resolve(), root.resolve()
    code_dir = root / "11_Oracle_Weather"
    if output == code_dir or output in code_dir.parents:
        raise ValueError("Choose a results subfolder, not a code/project folder")
    if output.is_relative_to(root) and not output.is_relative_to(code_dir):
        raise ValueError("Within the project, results must stay under 11_Oracle_Weather")
    marker = output / "run_mode.json"
    mode = {"experiment": "fixed_hw_oracle_v1", "smoke": smoke}
    if output.exists() and any(output.iterdir()):
        if not marker.exists() or inputs.load_json(marker) != mode:
            raise ValueError(
                "Refusing to mix oracle/debug/other results; use a separate output directory"
            )
    output.mkdir(parents=True, exist_ok=True)
    write_json(marker, mode)


def resume_completed(folder, stem, signature):
    """Skip a seed only when its completion marker and all saved artifacts match."""
    marker = folder / f"{stem}_metrics.json"
    if not marker.exists():
        return False
    metrics = inputs.load_json(marker)
    if metrics["signature"] != signature:
        raise ValueError("Saved fit uses changed data/settings/code. Use a new output directory.")
    for name, expected in metrics["artifacts_sha256"].items():
        path = folder / name
        if not path.exists() or inputs.file_hash(path) != expected:
            raise ValueError(f"Incomplete or modified saved fit: {path}")
    return True


def scores(y, prediction):
    """Compute test MSE, RMSE, MAE and R2 in the target's original units."""
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Non-finite predictions or targets")
    error = prediction - y
    mse = float(np.mean(error**2))
    denominator = float(np.sum((y - y.mean()) ** 2))
    if denominator <= 0:
        raise ValueError("Undefined R2 for a constant test target")
    return dict(
        mse=mse,
        rmse=float(np.sqrt(mse)),
        mae=float(np.mean(np.abs(error))),
        r2=float(1 - np.sum(error**2) / denominator),
    )


def fit_one(parts, setup, contract, reference, folder, seed, names, static, device, smoke):
    """Fit one window/model/seed, verify its checkpoint, then save paired errors.

    ``parts`` is train, validation, test. Only the first two are combined for
    fitting. ``reference`` contains the existing HW forecasts, not a new fit.
    """
    stem = f"seed_{seed}"
    if resume_completed(folder, stem, contract["signature"]):
        print(f"SKIP {setup['window']}/{setup['short']}/seed={seed}", flush=True)
        return
    verify_contract_files(contract)
    short = setup["short"]
    print(f"FIT {setup['window']}/{short}/seed={seed}", flush=True)
    start = time.perf_counter()
    limit = 128 if smoke else None
    test = parts[2]
    y = test["tabular_y"] if short == "XGB" else test["y"]
    baseline = inputs.check_baseline(test["rows"], y, reference)
    metadata = {
        "model": setup["model"],
        "short": short,
        "window": setup["window"],
        "seed": seed,
        "feature_block": "HIVE_PLUS_WEATHER_ORACLE",
        "baseline_feature_block": inputs.BLOCK,
        "setup": setup,
        "signature": contract["signature"],
        "smoke": smoke,
        "temporal_names": names,
        "static_names": static,
        "future_names": inputs.FUTURE,
        "tabular_names": list(test["tabular"].columns),
        "target": cfg.TARGET_COL,
        "hyperparameter_search": False,
        "new_early_stopping": False,
        "fresh_initialization": True,
        "epochs": None if short == "XGB" else (1 if smoke else setup["epochs"]),
    }
    # Fit from a fresh initialization; saved HW settings fix the training budget.
    if short == "XGB":
        X = pd.concat([part["tabular"].iloc[:limit] for part in parts[:2]], ignore_index=True)
        train_y = np.concatenate([part["tabular_y"][:limit] for part in parts[:2]])
        model = models.fit_xgb(X, train_y, setup, seed, smoke)
        prediction = model.predict(test["tabular"])
        checkpoint = folder / f"{stem}.ubj"
        temporary = folder / f"{stem}.tmp.ubj"
        model.save_model(temporary)
        replace_file(temporary, checkpoint)
        reloaded = models.XGBRegressor()
        reloaded.load_model(checkpoint)
        reproduced = reloaded.predict(test["tabular"])
        metadata["effective_xgb_params"] = models.xgb_parameters(setup, seed, smoke)
        history = pd.DataFrame({"boosting_rounds": [model.n_estimators]})
        n_final = len(train_y)
    else:
        arrays = tuple(
            np.concatenate([part[key][:limit] for part in parts[:2]])
            for key in ("X", "S", "F", "y")
        )
        model, scalers, history = models.fit_neural(
            short, arrays, setup, names, static, seed, device, smoke
        )
        test_arrays = tuple(test[k] for k in ("X", "S", "F"))
        prediction = models.predict_neural(model, test_arrays, scalers, device)
        checkpoint = folder / f"{stem}.pt"
        temporary = folder / f"{stem}.tmp.pt"
        metadata["n_scaler_origins"] = len(arrays[3])
        metadata["scaler_fit"] = "smoke fitting subset" if smoke else "train+validation"
        models.save_neural(temporary, model, scalers, metadata)
        replace_file(temporary, checkpoint)
        reloaded, loaded_scalers, _ = models.load_neural(checkpoint, device)
        reproduced = models.predict_neural(reloaded, test_arrays, loaded_scalers, device)
        n_final = len(arrays[3])
    # A saved checkpoint must reproduce the forecasts before the fit is accepted.
    if not np.allclose(prediction, reproduced, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Saved model does not reproduce its test predictions")
    verify_contract_files(contract)
    # Keep oracle and baseline predictions together on the same test observations.
    frame = test["rows"][inputs.KEYS + ["date", "hour", "latitude", "longitude"]].copy()
    for column, value in [
        ("seed", seed),
        ("feature_block", metadata["feature_block"]),
        ("model", setup["model"]),
        ("window", setup["window"]),
    ]:
        frame.insert(0, column, value)
    frame["y_true"], frame["y_pred"] = y, prediction
    frame["error"] = frame.y_pred - frame.y_true
    frame["abs_error"], frame["squared_error"] = frame.error.abs(), frame.error**2
    frame["baseline_y_true"] = baseline.y_true.to_numpy()
    frame["baseline_y_pred"] = baseline.y_pred.to_numpy()
    frame["baseline_squared_error"] = (frame.baseline_y_pred - frame.baseline_y_true) ** 2
    metric = scores(y, prediction)
    old = {
        "baseline_" + name: value
        for name, value in scores(baseline.y_true, baseline.y_pred).items()
    }
    metrics = {
        "window": setup["window"],
        "model": setup["model"],
        "short": short,
        "seed": seed,
        "smoke": smoke,
        "signature": contract["signature"],
        "n_final_fit": n_final,
        "n_test": len(y),
        "n_date_hour_groups": 98,
        "fit_seconds": time.perf_counter() - start,
        "epochs": metadata["epochs"],
        "batch_size": setup["batch"],
        "n_estimators": int(model.n_estimators) if short == "XGB" else None,
        **metric,
        **old,
    }
    metrics["mse_reduction_pct"] = 100 * (1 - metric["mse"] / old["baseline_mse"])
    write_csv(folder / f"{stem}_predictions.csv", frame)
    write_csv(folder / f"{stem}_history.csv", history)
    write_json(folder / f"{stem}_metadata.json", metadata)
    artifacts = [
        checkpoint,
        folder / f"{stem}_predictions.csv",
        folder / f"{stem}_history.csv",
        folder / f"{stem}_metadata.json",
    ]
    metrics["artifacts_sha256"] = {p.name: inputs.file_hash(p) for p in artifacts}
    write_json(folder / f"{stem}_metrics.json", metrics)  # Written last: this fit is complete.
    print(
        f"  RMSE={metric['rmse']:.4f}; baseline={old['baseline_rmse']:.4f}; "
        f"MSE reduction={metrics['mse_reduction_pct']:+.2f}%; {metrics['fit_seconds']:.1f}s",
        flush=True,
    )
    del model, reloaded
    sequential.clear_memory(device)


def summarize(output):
    """Rebuild aggregate CSVs from verified completed fits; do not train here."""
    records, predictions = [], []
    for path in sorted(output.glob("*/*/seed_*_metrics.json")):
        row = inputs.load_json(path)
        contract = inputs.load_json(path.parent / "run_contract.json")
        verify_contract_files(contract)
        resume_completed(path.parent, f"seed_{row['seed']}", contract["signature"])
        records.append({k: v for k, v in row.items() if k != "artifacts_sha256"})
        predictions.append(
            pd.read_csv(
                path.parent / f"seed_{row['seed']}_predictions.csv", dtype={"hive_id": "string"}
            )
        )
    if not records:
        return
    runs = pd.DataFrame(records)
    if runs.duplicated(["window", "model", "seed"]).any():
        raise ValueError("Duplicate saved seed fits")
    write_csv(output / "seed_metrics.csv", runs)
    write_csv(output / "seed_predictions.csv", pd.concat(predictions, ignore_index=True))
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
        baseline_mae_mean=("baseline_mae", "mean"),
        baseline_r2_mean=("baseline_r2", "mean"),
    )
    summary["mse_reduction_pct"] = 100 * (1 - summary.mse_mean / summary.baseline_mse_mean)
    summary["complete_ten_seed_production"] = summary.n_seeds.eq(10) & ~summary.smoke
    write_csv(output / "oracle_summary.csv", summary)
    print(
        summary[
            [
                "window",
                "model",
                "n_seeds",
                "rmse_mean",
                "mse_reduction_pct",
                "complete_ten_seed_production",
            ]
        ].to_string(index=False)
    )


def prepare_cases(args, windows, shorts, device):
    """Load each window once and check all ten HW seed pairs before any fitting."""
    print(
        "Checking dataset hashes, baseline configurations and paired test observations...",
        flush=True,
    )
    dataset, dataset_contract = inputs.verify_dataset(args.root)
    reference, reference_files = inputs.baseline_predictions(args.root, shorts)
    # Preflight all windows and their ten-seed baseline pairs before writing fits.
    prepared, cases = {}, []
    for window in windows:
        parts, names, static, tabular = inputs.load_window(args.root, dataset, window)
        if set(tabular) != set(dataset_contract["XGB"]["oracle_features"]):
            raise ValueError("Oracle tabular feature set changed")
        prepared[window] = (parts, names, static)
        for short in shorts:
            setup = inputs.saved_setup(args.root, window, short)
            for seed in inputs.SEEDS:
                inputs.check_baseline(
                    parts[2]["rows"],
                    parts[2]["tabular_y" if short == "XGB" else "y"],
                    reference[window, inputs.MODELS[short], seed],
                )
            contract = make_contract(
                args.root,
                dataset,
                setup,
                reference_files,
                names,
                static,
                tabular,
                args.smoke,
                device,
            )
            cases.append((setup, contract))
            budget = (
                f"trees={setup['selected_params']['n_estimators']}"
                if short == "XGB"
                else f"epochs={setup['epochs']}, batch={setup['batch']}"
            )
            print(
                f"Verified {window}/{short}: {len(parts[2]['y']):,} test observations; 98 groups; {budget}.",
                flush=True,
            )
    return prepared, cases, reference


def run_estimation():
    """Load settings, validate all cases, then resume or fit the requested seeds."""
    args = arguments()
    args.root = args.root.resolve()
    sys.path.insert(0, str(args.root / "06_Models"))
    global cfg, inputs, models, sequential, np, pd
    import model_config as cfg
    import oracle_data as inputs
    import oracle_models as models
    import sequential_models as sequential
    import numpy as np
    import pandas as pd

    if cfg.ROOT.resolve() != args.root:
        raise ValueError(
            "Wrong cached model_config module. Restart the Python kernel and use the intended --root."
        )
    if importlib.metadata.version("pytorch-forecasting") != "1.5.0":
        raise ValueError("Use pytorch-forecasting==1.5.0, matching the baseline TFT")
    seeds = (
        ([42, 0] if args.smoke else list(inputs.SEEDS))
        if args.seeds == "all"
        else [int(s) for s in args.seeds.split(",")]
    )
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds).issubset(inputs.SEEDS):
        raise ValueError("Choose distinct saved baseline seeds from 42,0,1,2,3,4,5,6,7,8")
    shorts = list(inputs.MODELS) if args.model == "all" else [args.model]
    windows = list(cfg.WINDOWS) if args.window == "all" else [args.window]
    device = sequential.setup_device(args.device)
    models.torch.set_num_threads(min(4, models.torch.get_num_threads()))
    output = args.output_dir or args.root / "11_Oracle_Weather" / (
        "smoke_results" if args.smoke else "results"
    )
    print(
        f"Oracle weather | models={shorts} | windows={windows} | seeds={seeds} | device={device}",
        flush=True,
    )
    print("Fresh fixed-setting refits. NO grid search. NO new early stopping.", flush=True)
    if args.smoke:
        print("SMOKE ONLY: shortened training; scores are NOT research results.", flush=True)

    prepared, cases, reference = prepare_cases(args, windows, shorts, device)
    if args.validate_only:
        print("Preflight passed. No output files written and no models trained.", flush=True)
        return
    # Production fits begin only after preflight; --validate-only returns above.
    prepare_output(output, args.root, args.smoke)
    for setup, contract in cases:
        parts, names, static = prepared[setup["window"]]
        folder = output / setup["window"] / setup["short"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "run_contract.json"
        # Preserve old signatures only for the recorded readability-only update.
        contract = inputs.source_history.reuse_saved_contract(contract, path, runner_path=__file__)
        if path.exists() and inputs.load_json(path)["signature"] != contract["signature"]:
            raise ValueError(f"Data/settings/code changed in {folder}; use a new --output-dir")
        write_json(path, contract)
        write_json(folder / "inherited_hw_settings.json", setup)
        for seed in seeds:
            fit_one(
                parts,
                setup,
                contract,
                reference[setup["window"], setup["model"], seed],
                folder,
                seed,
                names,
                static,
                device,
                args.smoke,
            )
        summarize(output)
    print(
        f"\nSaved {'SMOKE' if args.smoke else 'oracle'} outputs in: {output.resolve()}", flush=True
    )


def snapshot_path(path):
    """Choose a unique fallback filename when the usual report is locked."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return path.with_name(f"{path.stem}.pending-{stamp}-{uuid4().hex[:8]}{path.suffix}")


def export_reports(output, original_summary=None):
    """Rebuild summary CSVs; save a separate copy if a report is locked.

    Only the three combined reports get this fallback. Validation errors and
    errors saving individual fits still stop the run.
    """
    global write_csv
    output = Path(output).resolve()
    original_summary = original_summary or summarize
    original_write_csv = write_csv
    exports = {}

    def report_csv(path, frame):
        path = Path(path)
        if path.parent.resolve() != output or path.name not in REPORT_FILES:
            return original_write_csv(path, frame)
        try:
            original_write_csv(path, frame)
            exports[path.name] = dict(
                canonical_updated=True, current_file=str(path), rows=len(frame),
            )
        except PermissionError as error:
            snapshot = snapshot_path(path)
            try:
                frame.to_csv(snapshot, index=False)
            except PermissionError as snapshot_error:
                exports[path.name] = dict(
                    canonical_updated=False, current_file=None,
                    rows=len(frame), error=str(snapshot_error),
                )
                print(
                    f"WARNING: could not export {path.name}. Individual fitted results are retained; "
                    "close CSV viewers and rerun with --reports-only.", flush=True,
                )
            else:
                exports[path.name] = dict(
                    canonical_updated=False, current_file=str(snapshot),
                    rows=len(frame), error=str(error),
                )
                print(
                    f"WARNING: {path} could not be replaced and may be stale.\n"
                    f"Current report saved instead to: {snapshot}\n"
                    "Close Excel/CSV previews and rerun with --reports-only to refresh the usual filename. "
                    "Training can continue.", flush=True,
                )

    write_csv = report_csv
    try:
        original_summary(output)
    finally:
        write_csv = original_write_csv
    if not exports:
        print("No completed fits found; no reports written.", flush=True)
        return exports
    status = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "all_canonical_reports_updated": all(
            record["canonical_updated"] for record in exports.values()
        ),
        "exports": exports,
        "note": "Reports are derived from verified per-seed artifacts. Locked canonical files may be stale.",
    }
    status_path = output / "report_export_status.json"
    try:
        write_json(status_path, status)
    except PermissionError:
        alternative = snapshot_path(status_path)
        try:
            alternative.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        except PermissionError:
            print(
                "WARNING: could not save report-export status; use the report paths printed above.",
                flush=True,
            )
        else:
            print(
                f"WARNING: export status saved to {alternative}; the usual status file may be stale.",
                flush=True,
            )
    return exports


def rebuild_reports():
    """Read completed TE/TFT fits and rebuild CSV reports without training."""
    args = arguments()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "06_Models"))
    global inputs, pd
    import oracle_data as inputs
    import pandas as pd

    if inputs.cfg.ROOT.resolve() != root:
        raise ValueError("Wrong cached model_config module. Restart the kernel and use the intended --root.")
    output = (
        args.output_dir
        or root / "11_Oracle_Weather"
        / ("smoke_results" if args.smoke else "results")
    )
    expected_mode = {"experiment": "fixed_hw_oracle_v1", "smoke": args.smoke}
    if inputs.load_json(output / "run_mode.json") != expected_mode:
        raise ValueError("Wrong run mode; use --smoke for smoke results.")
    if list(output.glob("*/XGB/seed_*_metrics.json")):
        raise ValueError("Retired five-summary XGBoost fits found. Do not include them in current reports.")
    print("Rebuilding reports from saved fits. No models will be trained.", flush=True)
    exports = export_reports(output)
    if exports:
        print(
            f"Verified {exports['seed_metrics.csv']['rows']} completed fits. Reports: {output.resolve()}",
            flush=True,
        )


def main():
    """Select report-only mode or fixed-setting TE/TFT estimation."""
    global summarize
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reports-only", action="store_true")
    parser.add_argument("--model", choices=["all", "TE", "TFT", "XGB"], default=MODEL_SELECTION)
    extra, remaining = parser.parse_known_args()
    if extra.model == "XGB":
        parser.error(
            "The five-summary XGBoost experiment is retired. Run run_oracle_weather_indicators.py instead."
        )
    if extra.reports_only and "--validate-only" in remaining:
        parser.error("Choose --reports-only or --validate-only, not both.")
    original_argv = sys.argv[:]
    original_summary = summarize
    sys.argv[:] = [sys.argv[0], *remaining]
    try:
        if extra.reports_only:
            rebuild_reports()
        else:
            summarize = lambda output: export_reports(output, original_summary)
            print(
                "TE/TFT only; XGBoost with indicators has its own runner. Saved-fit checks are unchanged.",
                flush=True,
            )
            for model in (["TE", "TFT"] if extra.model == "all" else [extra.model]):
                sys.argv[:] = [original_argv[0], *remaining, "--model", model]
                run_estimation()
    finally:
        summarize = original_summary
        sys.argv[:] = original_argv


if __name__ == "__main__":
    main()
