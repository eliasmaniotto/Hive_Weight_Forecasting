"""Train only TFT on the existing bee data, independently of run_sequential.

Choose the window below, then run this file in Spyder. Selection is performed
once per window/information set; all ten final seeds use the selected setup.
Completed candidates and seeds resume automatically. Debug uses separate files.
"""

import argparse
import ast
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ParameterGrid

import model_config as cfg
import model_data as data
import sequential_models as sequential
import tft_model as tft


# User settings (also available as command-line options).
WINDOW_SELECTION = "late"       # early, mid, late, or all
DEVICE = "auto"                  # auto, cuda, or cpu
SEEDS = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]
BLOCKS = ["HIVE_CORE", "HIVE_PLUS_WEATHER"]
RUN_MODE = "full"                # debug: one candidate, two epochs, seed 42
BATCH_SIZE = 64                  # Match the saved LSTM/Transformer GPU fits.
MAX_EPOCHS = 120
PATIENCE = 12
GRID = {
    "hidden_size": [16, 32, 64],
    "attention_head_size": [2, 4],
    "dropout": [0.10, 0.20],
    "lr": [0.001, 0.0005],
}
HERE = Path(__file__).resolve().parent
KEYS = ["hive_id", "ts_hour"]


def replace_with_retry(temporary, destination, attempts=20, delay=0.25):
    """Atomically replace a file, tolerating brief Windows/Dropbox locks."""
    for attempt in range(attempts):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", default=WINDOW_SELECTION, choices=["all", *cfg.WINDOWS])
    parser.add_argument("--device", default=DEVICE, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seeds", help="Comma-separated final-fit seeds; default: all ten.")
    parser.add_argument("--blocks", default="both", choices=["both", *BLOCKS])
    parser.add_argument("--debug", action="store_true", default=RUN_MODE == "debug")
    parser.add_argument("--output-dir", type=Path, help="Optional separate output directory.")
    args = parser.parse_args()
    args.seeds = [int(seed.strip()) for seed in args.seeds.split(",")] if args.seeds else ([42] if args.debug else list(SEEDS))
    if not args.seeds or len(args.seeds) != len(set(args.seeds)) or not set(args.seeds) <= set(SEEDS):
        parser.error("Use distinct seeds from 42,0,1,2,3,4,5,6,7,8.")
    args.blocks = list(BLOCKS) if args.blocks == "both" else [args.blocks]
    if args.debug and args.output_dir and (
        args.output_dir.resolve() == (HERE / "results/tft").resolve()
        or args.output_dir.name in {"tft_results", "tft_results_batch64", "tft_results_smoothl1"}
    ):
        parser.error("Debug must not use a production TFT results folder.")
    args.output_dir = args.output_dir or HERE / (
        "debug_results/tft" if args.debug else "results/tft"
    )
    return args


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, sort_keys=True), encoding="utf-8")
    replace_with_retry(temporary, path)


def write_csv(path, frame):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    replace_with_retry(temporary, path)


def seed_everything(seed):
    random.seed(seed)
    sequential.set_seed(seed)


def file_hash(path):
    if path == Path(__file__):
        # Switching windows/devices/seeds does not change the fitted model's
        # contract; algorithm edits and the actual training settings still do.
        tree = ast.parse(path.read_text(encoding="utf-8"))
        controls = {"WINDOW_SELECTION", "DEVICE", "SEEDS", "BLOCKS", "RUN_MODE"}
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in controls for target in node.targets
            )
        )]
        return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_contract(window, names, static_names, args, candidates):
    paths = [
        cfg.INPUT_DIR / window / f"sequential_{sample}.csv"
        for sample in ("train", "validation", "test")
    ] + [Path(data.__file__), Path(cfg.__file__), Path(__file__), Path(tft.__file__), data.SEQUENCE_FEATURE_FILE]
    contract = {
        "files": {str(path.resolve()): file_hash(path) for path in paths},
        "temporal_names": list(names), "static_names": list(static_names),
        "target": cfg.TARGET_COL, "lookback": 25, "horizon": 4,
        "grid": candidates, "batch_size": BATCH_SIZE,
        "max_epochs": 2 if args.debug else MAX_EPOCHS,
        "selection_seed": 42, "patience": PATIENCE, "weight_decay": 0.001,
        "loss": "SmoothL1Loss(beta=1)",
        "checkpoint_selection": "validation_SmoothL1",
        "hyperparameter_selection": "validation_RMSE",
        "debug": args.debug,
        "versions": {n: importlib.metadata.version(n) for n in
                     ("pytorch-forecasting", "torch", "lightning", "numpy", "pandas", "scikit-learn")},
    }
    signature = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    return contract, signature


def reuse_relocated_contract(path, contract, signature):
    """Keep existing signatures after the documented results-folder move.

    Data hashes, model settings and dependency versions must still agree.
    Only explicitly recorded path-only source revisions are interchangeable.
    """
    if not path.exists():
        return contract, signature
    saved = json.loads(path.read_text())
    if saved["signature"] == signature:
        return contract, signature
    record = json.loads((HERE / "documentation/results_relocation.json").read_text())

    def normalize(value):
        from pathlib import PureWindowsPath

        settings = {key: item for key, item in value.items() if key not in {"signature", "files"}}
        files = {}
        for filename, digest in value["files"].items():
            absolute = PureWindowsPath(filename)
            for root in [str(cfg.ROOT), *record["legacy_roots"]]:
                try:
                    relative = absolute.relative_to(PureWindowsPath(root)).as_posix()
                    break
                except ValueError:
                    continue
            else:
                raise RuntimeError(f"Unknown TFT source root: {filename}")
            for old, new in record.get("directory_moves", {}).items():
                if relative == old or relative.startswith(old + "/"):
                    relative = new + relative[len(old):]
                    break
            known = record["tft_source_hashes"].get(relative, [])
            files[relative] = known[0] if digest in known else digest
        settings["files"] = files
        return settings

    if normalize(saved) != normalize(contract):
        raise RuntimeError(f"Data/code/settings changed in {path.parent}; use a new --output-dir.")
    return {key: value for key, value in saved.items() if key != "signature"}, saved["signature"]


def check_same_observations(rows, y, reference, label):
    left = rows[KEYS + ["date", "hour"]].copy().assign(y_true=y)
    right = reference[KEYS + ["date", "hour", "y_true"]].copy()
    for frame in (left, right):
        frame["hive_id"] = frame["hive_id"].astype("string").str.strip()
        frame["ts_hour"] = pd.to_datetime(frame["ts_hour"])
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        if frame.duplicated(KEYS).any():
            raise RuntimeError(f"Duplicate test identifiers: {label}.")
        frame.sort_values(KEYS, inplace=True, ignore_index=True)
    if len(left) != len(right) or not left.drop(columns="y_true").equals(right.drop(columns="y_true")):
        raise RuntimeError(f"Test identifiers/dates/hours differ: {label}.")
    if not np.allclose(left.y_true, right.y_true, atol=1e-6, rtol=0):
        raise RuntimeError(f"Test targets differ: {label}.")
    if len(left[["date", "hour"]].drop_duplicates()) != 98:
        raise RuntimeError(f"Expected 98 test date-hour groups: {label}.")


def prepare_window(window_id, window_name, window, blocks):
    features = data.sequential_features()
    frames = data.load_sequence_periods(window_id, window_name, window)
    samples = {
        block: [data.prepare_sequences(frame, block, features) for frame in frames]
        for block in blocks
    }
    reference_file = cfg.ROOT / "06_Models/results/seed_predictions.csv"
    reference = pd.read_csv(reference_file, dtype={"hive_id": "string"}, usecols=[
        "window", "model", "feature_block", "seed", *KEYS, "date", "hour", "y_true"
    ])
    reference = reference.loc[(reference.window == window_name) &
                              (reference.model == "TransformerEncoder") & (reference.seed == 42)]
    for block, parts in samples.items():
        for rows, X, S, y, names in parts:
            if not len(y) or X.shape[1] != 25 or not all(np.isfinite(a).all() for a in (X, S, y)):
                raise RuntimeError(f"Incomplete/non-finite {window_name}/{block} inputs.")
            if not rows.hour.isin(cfg.FORECAST_HOURS).all():
                raise RuntimeError("Unexpected forecast-origin hours.")
        rows, _, _, y, _ = parts[2]
        check_same_observations(rows, y, reference.loc[reference.feature_block == block], f"{window_name}/{block}")
        print(f"Verified {window_name}/{block}: N={len(y):,}, 98 date-hour groups; existing targets/IDs match.")
    if len(blocks) == 2:
        left, right = samples[blocks[0]][2], samples[blocks[1]][2]
        check_same_observations(left[0], left[3], right[0].assign(y_true=right[3]), "H versus H+W")
    return features, samples


def fit_model(train, names, static_names, scalers, params, seed, device, epochs, validation=None):
    seed_everything(seed)
    model = tft.BeeTFT(names, static_names, params, scalers["temporal"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=0.001)
    loss_function = torch.nn.SmoothL1Loss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*(torch.as_tensor(a, dtype=torch.float32) for a in train)),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )
    best_loss, best_epoch, stale, best_state = float("inf"), epochs, 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_s, batch_y in loader:
            batch_x, batch_s, batch_y = (a.to(device) for a in (batch_x, batch_s, batch_y))
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch_x, batch_s), batch_y)
            if not torch.isfinite(loss):
                raise RuntimeError("TFT training loss became non-finite.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_y)
        row = {"epoch": epoch, "train_smooth_l1": total_loss / len(train[2])}
        if validation is not None:
            vx, vs, vy = validation
            prediction = tft.predict_scaled(model, vx, vs, device)
            mse = float(np.mean((prediction.astype(float) - vy.astype(float)) ** 2))
            residual = np.abs(prediction.astype(float) - vy.astype(float))
            valid_loss = float(
                np.mean(np.where(residual < 1.0, 0.5 * residual**2, residual - 0.5))
            )
            row["validation_smooth_l1"] = valid_loss
            row["validation_RMSE"] = float(np.sqrt(mse) * scalers["target"].scale_[0])
            if valid_loss < best_loss - 1e-5:
                best_loss, best_epoch, stale = valid_loss, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
        history.append(row)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            suffix = (
                f" | valid_smooth_l1={row['validation_smooth_l1']:.5f}"
                f" | valid_RMSE={row['validation_RMSE']:.4f}"
                if validation is not None else ""
            )
            print(f"      epoch {epoch}/{epochs} | train_loss={row['train_smooth_l1']:.5f}{suffix}", flush=True)
        if validation is not None and stale >= PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, pd.DataFrame(history)


def tune(parts, names, static_names, candidates, folder, signature, args, device):
    selection_file = folder / "selection.json"
    if selection_file.exists():
        selection = json.loads(selection_file.read_text())
        if selection["signature"] != signature:
            raise RuntimeError("Saved TFT selection has different data/settings; use a new output directory.")
        print("  Reusing completed validation selection.")
        return selection
    scalers = tft.fit_scalers(*parts[0][1:4])
    train = tft.scale_arrays(*parts[0][1:4], scalers)
    valid = tft.scale_arrays(*parts[1][1:4], scalers)
    candidate_file = folder / "validation_candidates.csv"
    completed = pd.read_csv(candidate_file).to_dict("records") if candidate_file.exists() else []
    for index, params in enumerate(candidates):
        if any(int(row["candidate"]) == index for row in completed):
            continue
        print(f"  Candidate {index + 1}/{len(candidates)}: {params}", flush=True)
        model, epoch, history = fit_model(
            train, names, static_names, scalers, params, 42, device,
            2 if args.debug else MAX_EPOCHS, validation=valid,
        )
        prediction = tft.predict_scaled(model, valid[0], valid[1], device)
        valid_rmse = cfg.rmse(valid[2], prediction) * scalers["target"].scale_[0]
        completed.append({"candidate": index, **params, "best_epoch": epoch, "validation_RMSE": valid_rmse})
        write_csv(folder / f"candidate_{index:02d}_history.csv", history)
        write_csv(candidate_file, pd.DataFrame(completed))
        print(f"    best epoch={epoch} | validation_RMSE={valid_rmse:.4f}", flush=True)
        del model
        sequential.clear_memory(device)
    winner = min(completed, key=lambda row: row["validation_RMSE"])
    selection = {
        "signature": signature, "params": candidates[int(winner["candidate"])],
        "best_epoch": int(winner["best_epoch"]), "validation_RMSE": float(winner["validation_RMSE"]),
    }
    write_json(selection_file, selection)
    return selection


def score(y, prediction):
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    errors = prediction - y
    mse = float(np.mean(errors ** 2))
    denominator = float(np.sum((y - y.mean()) ** 2))
    return {"test_MSE": mse, "test_RMSE": float(np.sqrt(mse)),
            "test_MAE": float(np.mean(np.abs(errors))),
            "test_R2": float(1 - np.sum(errors ** 2) / denominator) if denominator else None}


def final_fit(parts, names, static_names, selection, folder, window, block, seed, signature, device):
    stem = f"seed_{seed}"
    metrics_path = folder / f"{stem}_metrics.json"
    predictions_path = folder / f"{stem}_predictions.csv"
    weights_path = folder / f"{stem}_variable_selection.csv"
    checkpoint_path = folder / f"{stem}.pt"
    if all(p.exists() for p in (metrics_path, predictions_path, weights_path, checkpoint_path)):
        if json.loads(metrics_path.read_text())["signature"] != signature:
            raise RuntimeError("Saved final fit uses different data/settings.")
        print(f"  SKIP {window}/{block}/seed={seed}", flush=True)
        return

    print(f"  FIT {window}/{block}/seed={seed}", flush=True)
    started = time.perf_counter()
    raw_final = tuple(np.concatenate([parts[0][index], parts[1][index]]) for index in (1, 2, 3))
    scalers = tft.fit_scalers(*raw_final)
    train = tft.scale_arrays(*raw_final, scalers)
    test_rows, X_test, S_test, y_test, _ = parts[2]
    model, _, history = fit_model(
        train, names, static_names, scalers, selection["params"], seed, device, selection["best_epoch"]
    )
    prediction = tft.predict_original(model, X_test, S_test, scalers, device)
    metadata = {
        "model": tft.MODEL_NAME, "window": window, "feature_block": block, "seed": seed,
        "params": selection["params"], "epochs": selection["best_epoch"], "batch_size": BATCH_SIZE,
        "temporal_names": list(names), "static_names": list(static_names), "target": cfg.TARGET_COL,
        "signature": signature, "scaler_fit": "train+validation", "n_scaler_origins": len(raw_final[2]),
        "lookback": 25, "horizon": 4, "decoder": "one aggregate target; deterministic endpoint clock only",
    }
    tft.save_checkpoint(checkpoint_path, model, scalers, metadata)
    reloaded, saved_scalers, _ = tft.load_checkpoint(checkpoint_path, device)
    reproduced = tft.predict_original(reloaded, X_test, S_test, saved_scalers, device)
    if not np.allclose(prediction, reproduced, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Reloaded TFT checkpoint failed to reproduce predictions.")
    del reloaded

    scaled_test = tft.scale_arrays(X_test, S_test, y_test, scalers)
    weights = tft.selection_weights(model, scaled_test[0], scaled_test[1], device)
    for column, value in (("window", window), ("model", tft.MODEL_NAME), ("feature_block", block), ("seed", seed)):
        weights[column] = value
    frame = test_rows[KEYS + ["date", "hour", cfg.LAT_COL, cfg.LON_COL]].copy()
    for column, value in (("seed", seed), ("feature_block", block), ("model", tft.MODEL_NAME), ("window", window)):
        frame.insert(0, column, value)
    frame["y_true"], frame["y_pred"] = y_test, prediction
    frame["error"] = frame.y_pred - frame.y_true
    frame["abs_error"], frame["squared_error"] = frame.error.abs(), frame.error ** 2
    metrics = {"window": window, "feature_block": block, "model": tft.MODEL_NAME, "seed": seed,
               "n_train": len(parts[0][3]), "n_valid": len(parts[1][3]), "n_test": len(y_test),
               "n_features": len(names) + len(static_names), "epochs": selection["best_epoch"],
               "batch_size": BATCH_SIZE,
               "selection_valid_RMSE": selection["validation_RMSE"],
               "fit_seconds": time.perf_counter() - started, "signature": signature, **score(y_test, prediction)}
    write_csv(predictions_path, frame)
    write_csv(weights_path, weights)
    write_csv(folder / f"{stem}_history.csv", history)
    write_json(metrics_path, metrics)  # Completion marker is written last.
    print(f"    RMSE={metrics['test_RMSE']:.4f} | MAE={metrics['test_MAE']:.4f} | "
          f"R2={metrics['test_R2']:.4f} | {metrics['fit_seconds']:.1f}s", flush=True)
    del model
    sequential.clear_memory(device)


def summarize(output):
    files = sorted(output.glob("*/*/seed_*_metrics.json"))
    if not files:
        return
    runs, predictions, weights = [], [], []
    for path in files:
        metrics = json.loads(path.read_text())
        stem = f"seed_{metrics['seed']}"
        runs.append(metrics)
        predictions.append(pd.read_csv(path.parent / f"{stem}_predictions.csv"))
        weights.append(pd.read_csv(path.parent / f"{stem}_variable_selection.csv"))
    runs = pd.DataFrame(runs)
    write_csv(output / "seed_runs.csv", runs)
    write_csv(output / "seed_predictions.csv", pd.concat(predictions, ignore_index=True))
    weights = pd.concat(weights, ignore_index=True)
    write_csv(output / "variable_selection_by_seed.csv", weights)
    summary = runs.groupby(["window", "model", "feature_block"], as_index=False).agg(
        n_seeds=("seed", "nunique"), test_RMSE_mean=("test_RMSE", "mean"), test_RMSE_sd=("test_RMSE", "std"),
        test_MSE_mean=("test_MSE", "mean"), test_MAE_mean=("test_MAE", "mean"), test_MAE_sd=("test_MAE", "std"),
        test_R2_mean=("test_R2", "mean"), test_R2_sd=("test_R2", "std"),
    )
    write_csv(output / "tft_summary.csv", summary)
    selection = weights.groupby(["window", "model", "feature_block", "branch", "feature"], as_index=False).agg(
        weight_mean=("weight", "mean"), weight_sd=("weight", "std"), n_seeds=("seed", "nunique")
    )
    write_csv(output / "variable_selection_summary.csv", selection)
    print(summary.to_string(index=False))


def main():
    args = arguments()
    device = sequential.setup_device(args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if importlib.metadata.version("pytorch-forecasting") != "1.5.0":
        raise RuntimeError("Use pytorch-forecasting==1.5.0 as specified in requirements_tft.txt.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mode_path = args.output_dir / "run_mode.json"
    if mode_path.exists() and json.loads(mode_path.read_text())["debug"] != args.debug:
        raise RuntimeError("Debug and production results must use different folders.")
    write_json(mode_path, {"debug": args.debug})
    candidates = list(ParameterGrid(GRID))
    if args.debug:
        candidates = [dict(hidden_size=16, attention_head_size=2, dropout=0.10, lr=0.001)]
    print(f"TFT only | window={args.window} | seeds={args.seeds} | device={device} | "
          f"batch_size={BATCH_SIZE} | debug={args.debug}", flush=True)
    print(f"{len(candidates)} validation candidates per information set. Outputs: {args.output_dir}", flush=True)
    windows, _ = cfg.select_windows(args.window)
    for window_id, window_name, window in windows:
        features, samples = prepare_window(window_id, window_name, window, args.blocks)
        for block, parts in samples.items():
            names = list(parts[0][4])
            static_names = list(features["static"])
            folder = args.output_dir / window_name / block
            folder.mkdir(parents=True, exist_ok=True)
            contract, signature = run_contract(window_name, names, static_names, args, candidates)
            contract_path = folder / "run_contract.json"
            contract, signature = reuse_relocated_contract(contract_path, contract, signature)
            if not contract_path.exists():
                write_json(contract_path, {"signature": signature, **contract})
            selection = tune(parts, names, static_names, candidates, folder, signature, args, device)
            for seed in args.seeds:
                final_fit(parts, names, static_names, selection, folder, window_name, block, seed, signature, device)
                summarize(args.output_dir)
    print(f"\nSaved TFT outputs in: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
