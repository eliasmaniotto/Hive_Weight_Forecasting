"""Evaluate models, save forecasts, and persist fitted estimators."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import model_config as cfg


NEURAL_MODELS = {"FNN", "LSTM", "TransformerEncoder"}


def score(result):
    return {
        "selection_valid_RMSE": float(result.valid_rmse),
        "refit_train_R2": float(r2_score(result.y_train, result.p_train)),
        "refit_valid_RMSE": cfg.rmse(result.y_valid, result.p_valid),
        "refit_valid_R2": float(r2_score(result.y_valid, result.p_valid)),
        "test_RMSE": cfg.rmse(result.y_test, result.p_test),
        "test_MSE": float(mean_squared_error(result.y_test, result.p_test)),
        "test_MAE": float(mean_absolute_error(result.y_test, result.p_test)),
        "test_R2": float(r2_score(result.y_test, result.p_test)),
    }


def print_score(model_name, block, values):
    print(
        f"{model_name:20s} | {block:28s} | "
        f"refit_train_R2={values['refit_train_R2']:.4f} | "
        f"selection_valid_RMSE={values['selection_valid_RMSE']:.4f} | "
        f"test_RMSE={values['test_RMSE']:.4f} | "
        f"test_MAE={values['test_MAE']:.4f} | "
        f"test_R2={values['test_R2']:.4f}"
    )


def add_result(rows, predictions, model_name, block, window_id, window_name, window, result):
    """Append one metric row and one test-prediction frame."""
    values = score(result)
    train_start, valid_start, test_start, test_end = window
    rows.append({
        "window": window_id,
        "window_name": window_name,
        "model": model_name,
        "feature_block": block,
        "train_start": train_start.date(),
        "train_end": (valid_start - pd.Timedelta(days=1)).date(),
        "valid_start": valid_start.date(),
        "valid_end": (test_start - pd.Timedelta(days=1)).date(),
        "test_start": test_start.date(),
        "test_end": test_end.date(),
        "n_train": len(result.y_train),
        "n_valid": len(result.y_valid),
        "n_test": len(result.y_test),
        "n_features": result.n_features,
        "best_params": json.dumps(result.best_params, sort_keys=True),
        **values,
    })

    prediction = result.test_rows[
        [cfg.HIVE_COL, cfg.TIME_COL, "date", "hour", cfg.LAT_COL, cfg.LON_COL]
    ].copy()
    prediction.insert(0, "feature_block", block)
    prediction.insert(0, "model", model_name)
    prediction.insert(1, "window_name", window_name)
    prediction.insert(0, "window", window_id)
    prediction["y_true"] = result.y_test
    prediction["y_pred"] = result.p_test
    prediction["error"] = prediction["y_pred"] - prediction["y_true"]
    prediction["abs_error"] = prediction["error"].abs()
    prediction["squared_error"] = prediction["error"] ** 2
    predictions.append(prediction)
    print_score(model_name, block, values)


def _artifact_stem(window_id, window_name, model_name, block):
    safe = lambda value: "".join(
        char.lower() if char.isalnum() else "_" for char in str(value)
    ).strip("_")
    return (
        f"window_{int(window_id):02d}_{safe(window_name)}__"
        f"{safe(model_name)}__{safe(block)}"
    )


def save_model(run_dir, family, window_id, window_name, model_name, block, features, result):
    """Save the exact estimator used for test forecasts."""
    folder = Path(run_dir) / "saved_models"
    folder.mkdir(parents=True, exist_ok=True)
    stem = _artifact_stem(window_id, window_name, model_name, block)

    if model_name in NEURAL_MODELS:
        model_file = folder / f"{stem}.pt"
        result.model.eval()
        result.model.to("cpu")
        torch.save(result.model, model_file)
        serializer = "torch"
    else:
        model_file = folder / f"{stem}.joblib"
        joblib.dump(result.model, model_file)
        serializer = "joblib"

    metadata = {
        "artifact_version": 1,
        "model_family": family,
        "window": int(window_id),
        "window_name": window_name,
        "model": model_name,
        "feature_block": block,
        "feature_names": list(features),
        "target_col": cfg.TARGET_COL,
        "selection_valid_rmse": float(result.valid_rmse),
        "best_params": result.best_params,
        "n_features": int(result.n_features),
        "serializer": serializer,
        "model_file": model_file.name,
    }
    metadata_file = folder / f"{stem}.json"
    metadata_file.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata_file


def load_model(run_dir, window_id, window_name, model_name, block, device="cpu"):
    """Load a current or legacy fitted estimator and its metadata."""
    folder = Path(run_dir) / "saved_models"
    metadata_file = folder / f"{_artifact_stem(window_id, window_name, model_name, block)}.json"
    if not metadata_file.exists():
        raise FileNotFoundError(f"Missing fitted-model metadata: {metadata_file}")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    model_file = folder / metadata["model_file"]
    if metadata["serializer"] == "torch":
        try:
            model = torch.load(model_file, map_location=device, weights_only=False)
        except TypeError:
            model = torch.load(model_file, map_location=device)
        model.to(device)
        model.eval()
    else:
        model = joblib.load(model_file)
    return model, metadata


def save_tables(out_dir, prefix, metric_rows, prediction_rows, config_rows):
    """Write the same CSV schema used by statistics and feature importance."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out_dir / f"{prefix}_metrics_by_window_4h.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        out_dir / f"{prefix}_test_predictions_4h.csv", index=False
    )
    pd.DataFrame(config_rows).to_csv(
        out_dir / f"{prefix}_run_configuration_4h.csv", index=False
    )

    summary = (
        metrics.groupby(["model", "feature_block"], as_index=False)
        .agg(
            n_windows=("window", "nunique"),
            mean_refit_train_R2=("refit_train_R2", "mean"),
            mean_selection_valid_RMSE=("selection_valid_RMSE", "mean"),
            mean_test_RMSE=("test_RMSE", "mean"),
            mean_test_MSE=("test_MSE", "mean"),
            mean_test_MAE=("test_MAE", "mean"),
            mean_test_R2=("test_R2", "mean"),
        )
        .sort_values(["mean_test_RMSE", "mean_test_MAE"])
    )
    summary.to_csv(out_dir / f"{prefix}_summary_by_model_feature_block_4h.csv", index=False)
    return metrics, summary
