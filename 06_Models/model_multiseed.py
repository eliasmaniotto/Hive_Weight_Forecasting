"""Complete the ten-seed experiment after hyperparameters have been selected.

Run run_tabular.py or run_sequential.py. They call this module automatically;
there is no separate command to run here. TFT has its own runner.

Start reading at run_models(), just below the settings. Its workflow is:
    1. Load the same training, validation and test datasets.
    2. Read the selected settings and reuse the saved seed-42 predictions.
    3. Refit missing seeds 0-8 on training + validation, with settings fixed.
    4. Save each seed's predictions and update the ten-seed summaries.

The later sections contain the helpers for these steps. Here, "baseline"
means the saved seed-42 fit, not the naive forecasting benchmark. Neural
refits also retain the selected epoch count; no new grid search is run.
"""

from __future__ import annotations

import gc
import json
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import model_config as cfg
import model_data as data
import model_outputs as output
import sequential_models as sequential
import tabular_models as tabular


# %% 1. Experiment settings and existing output folders

ADDITIONAL_SEEDS = list(range(9))
REFERENCE_SEED = 42
BASELINE_METRIC_ATOL = 1e-6

MODELS = ["RandomForest", "XGBoost", "FNN", "LSTM", "TransformerEncoder"]
BLOCKS = ["HIVE_CORE", "HIVE_PLUS_WEATHER"]
TABULAR_MODELS = {"RandomForest", "XGBoost", "FNN"}
ALL_TABULAR_MODELS = TABULAR_MODELS | {"LinearRegression", "ElasticNet"}

TABULAR_RESULTS = cfg.ROOT / "06_Models" / "results/tabular"
SEQUENTIAL_RESULTS = (
    cfg.ROOT / "06_Models" / "results/sequential"
)
# Combined reports live here; individual seed files stay with their family.
OUT_DIR = cfg.ROOT / "06_Models" / "results"
PREDICTION_DIR = OUT_DIR
RUNS_FILE = OUT_DIR / "seed_runs.csv"


# %% 2. Main workflow: reuse seed 42, fit seeds 0-8, save summaries


def run_models(window_selection, model_names, device) -> None:
    """Complete ten fixed-configuration seeds for this runner's stochastic models."""
    # LR and EN need only the single deterministic fit saved by run_tabular.py.
    unknown = set(model_names) - ALL_TABULAR_MODELS - {"LSTM", "TransformerEncoder"}
    if unknown or len(set(model_names)) != len(model_names):
        raise ValueError(f"Unknown or repeated models: {model_names}")
    model_names = [name for name in model_names if name in MODELS]
    if not model_names:
        return
    if len(set(ADDITIONAL_SEEDS)) != len(ADDITIONAL_SEEDS):
        raise ValueError("ADDITIONAL_SEEDS contains duplicates.")
    if REFERENCE_SEED in ADDITIONAL_SEEDS:
        raise ValueError("REFERENCE_SEED must not also be an additional seed.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for model_name in model_names:
        prediction_path("early", "HIVE_CORE", model_name, REFERENCE_SEED).parent.mkdir(
            parents=True, exist_ok=True
        )
    windows, run_label = cfg.select_windows(window_selection)
    has_tabular = bool(set(model_names) & TABULAR_MODELS)
    has_sequential = bool(set(model_names) - TABULAR_MODELS)
    tabular_features = data.tabular_features() if has_tabular else None
    sequence_features = data.sequential_features() if has_sequential else None
    runs = load_runs()
    initial_count = len(runs)

    print("=" * 90)
    print("Ten-seed estimation: selected hyperparameters held fixed")
    print(f"Windows: {run_label} | device: {device}")
    print(f"Existing reference seed: {REFERENCE_SEED}")
    print(f"Additional seeds: {ADDITIONAL_SEEDS}")
    print(f"Models: {model_names}")
    print(f"Outputs: {OUT_DIR}")

    for window_id, window_name, window in windows:
        # Load only the model families requested by the calling runner.
        if has_tabular:
            tab_train, tab_valid, tab_test = data.load_tabular_periods(
                window_id, window_name, window
            )
        if has_sequential:
            seq_train, seq_valid, seq_test = data.load_sequence_periods(
                window_id, window_name, window
            )
        print("\n" + "=" * 90)
        print(f"Window: {window_name}")

        for model_name in model_names:
            for block in BLOCKS:
                # Fix the configuration and feature order before changing the seed.
                metadata = model_metadata(model_name, window_id, window_name, block)
                expected_features = (
                    tabular_features["blocks"][block]
                    if model_name in TABULAR_MODELS
                    else data.sequence_variables(block, sequence_features)
                    + sequence_features["static"]
                )
                if metadata["feature_names"] != expected_features:
                    raise RuntimeError(
                        f"Feature contract changed for {window_name}/{block}/{model_name}."
                    )

                runs, reference_predictions = add_baseline(
                    runs, model_name, window_name, block
                )
                for seed in ADDITIONAL_SEEDS:
                    # A complete saved fit is checked and reused, not trained again.
                    if completed(
                        runs,
                        window_name,
                        block,
                        model_name,
                        seed,
                        reference_predictions,
                    ):
                        print(f"  SKIP {window_name}/{block}/{model_name}/seed={seed}")
                        continue

                    sequential.clear_memory(device)
                    set_all_seeds(seed)
                    print(f"  FIT  {window_name}/{block}/{model_name}/seed={seed}")
                    started = time.perf_counter()
                    if model_name in {"RandomForest", "XGBoost"}:
                        result = fit_tree_final(
                            model_name,
                            tab_train,
                            tab_valid,
                            tab_test,
                            tabular_features["blocks"][block],
                            metadata,
                            seed,
                        )
                    elif model_name == "FNN":
                        result = fit_fnn_final(
                            tab_train,
                            tab_valid,
                            tab_test,
                            tabular_features["blocks"][block],
                            metadata,
                            seed,
                            device,
                        )
                    else:
                        result = fit_sequential_final(
                            model_name,
                            seq_train,
                            seq_valid,
                            seq_test,
                            block,
                            sequence_features,
                            metadata,
                            seed,
                            device,
                        )
                    elapsed = time.perf_counter() - started
                    # Save only after confirming the same test origins and targets.
                    scores = output.score(result)
                    predictions = prediction_frame(
                        result, window_name, block, model_name, seed
                    )
                    verify_test_rows(predictions, reference_predictions)
                    predictions.to_csv(
                        prediction_path(window_name, block, model_name, seed),
                        index=False,
                    )
                    runs = upsert_run(
                        runs,
                        {
                            "window": window_name,
                            "feature_block": block,
                            "model": model_name,
                            "seed": seed,
                            "source": "additional_final_refit",
                            "rmse": scores["test_RMSE"],
                            "mae": scores["test_MAE"],
                            "r2": scores["test_R2"],
                            "n_test": len(result.y_test),
                            "fit_seconds": elapsed,
                        },
                    )
                    print(
                        f"       RMSE={scores['test_RMSE']:.4f} | "
                        f"MAE={scores['test_MAE']:.4f} | "
                        f"R2={scores['test_R2']:.4f} | {elapsed:.1f}s"
                    )
                    del result
                    sequential.clear_memory(device)
                    gc.collect()

    # Do not rewrite complete saved results: their hashes are used by later experiments.
    reports = [OUT_DIR / name for name in ("seed_summary.csv", "seed_predictions.csv")]
    reports_current = all(
        path.exists() and path.stat().st_mtime_ns >= RUNS_FILE.stat().st_mtime_ns
        for path in reports
    )
    if len(runs) != initial_count or not reports_current:
        summary = write_summary(runs)
        combine_prediction_parts()
    else:
        summary = pd.read_csv(OUT_DIR / "seed_summary.csv")
    print("\n" + "=" * 90)
    if summary.empty:
        print(f"No complete {1 + len(ADDITIONAL_SEEDS)}-seed model groups yet.")
    else:
        print(summary.round(5).to_string(index=False))
    print(f"\nSaved multi-seed outputs in: {OUT_DIR}")


# %% 3. Load and check the saved hyperparameter selection


@contextmanager
def result_paths(run_mode: str):
    """Temporarily use debug folders, then restore the production paths on exit."""
    global TABULAR_RESULTS, SEQUENTIAL_RESULTS, OUT_DIR, PREDICTION_DIR, RUNS_FILE
    if run_mode not in {"full", "debug"}:
        raise ValueError("RUN_MODE must be 'full' or 'debug'.")
    original = TABULAR_RESULTS, SEQUENTIAL_RESULTS, OUT_DIR, PREDICTION_DIR, RUNS_FILE
    if run_mode == "debug":
        root = cfg.ROOT / "06_Models" / "debug_results"
        TABULAR_RESULTS = root / TABULAR_RESULTS.name
        SEQUENTIAL_RESULTS = root / SEQUENTIAL_RESULTS.name
        OUT_DIR = root
        PREDICTION_DIR = OUT_DIR
        RUNS_FILE = OUT_DIR / "seed_runs.csv"
    try:
        yield
    finally:
        TABULAR_RESULTS, SEQUENTIAL_RESULTS, OUT_DIR, PREDICTION_DIR, RUNS_FILE = (
            original
        )


def result_dir(model_name: str, window_name: str) -> Path:
    """Find the folder containing this model's selected seed-42 fit."""
    family = TABULAR_RESULTS if model_name in ALL_TABULAR_MODELS else SEQUENTIAL_RESULTS
    return family / f"run_{window_name}"


def model_metadata(
    model_name: str,
    window_id: int,
    window_name: str,
    block: str,
) -> dict:
    """Read the persisted configuration selected by the original grid search."""
    folder = result_dir(model_name, window_name) / "saved_models"
    matches = []
    for path in folder.glob("*.json"):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if (
            metadata.get("model") == model_name
            and metadata.get("feature_block") == block
            and int(metadata.get("window")) == window_id
            and metadata.get("window_name") == window_name
        ):
            metadata["metadata_file"] = str(path)
            matches.append(metadata)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one saved configuration for {window_name}/{block}/{model_name}; "
            f"found {len(matches)} in {folder}."
        )
    return matches[0]


def original_output_files(model_name: str, window_name: str) -> tuple[Path, Path]:
    """Locate the selection runner's metric and prediction CSVs."""
    folder = result_dir(model_name, window_name)
    prefix = "tabular" if model_name in ALL_TABULAR_MODELS else "sequential"
    return (
        folder / f"{prefix}_metrics_by_window_4h.csv",
        folder / f"{prefix}_test_predictions_4h.csv",
    )


def load_selection_rows(model_name: str, window_name: str) -> tuple[list, list]:
    """Preserve other models when adding a newly selected seed-42 fit."""
    metrics_file, predictions_file = original_output_files(model_name, window_name)
    if metrics_file.exists() != predictions_file.exists():
        raise RuntimeError(f"Incomplete selection outputs in {metrics_file.parent}.")
    if not metrics_file.exists():
        return [], []
    return (
        pd.read_csv(metrics_file).to_dict("records"),
        [pd.read_csv(predictions_file, low_memory=False)],
    )


def selection_is_saved(
    model_name, window_id, window_name, block, feature_names, test_rows
):
    """Return True for a verified saved selection, or False for a new case.

    Incomplete or inconsistent saved files raise an error. This prevents a new
    hyperparameter selection from being combined with older additional seeds.
    """
    folder = result_dir(model_name, window_name)
    stem = output._artifact_stem(window_id, window_name, model_name, block)
    artifacts = list((folder / "saved_models").glob(f"{stem}.*"))
    metric_rows, prediction_rows = load_selection_rows(model_name, window_name)
    selected = [
        row
        for row in metric_rows
        if row["model"] == model_name
        and row["feature_block"] == block
        and row["window_name"] == window_name
    ]
    has_predictions = any(
        (
            frame["model"].eq(model_name)
            & frame["feature_block"].eq(block)
            & frame["window_name"].eq(window_name)
        ).any()
        for frame in prediction_rows
    )
    if not selected and not has_predictions and not artifacts:
        # Additional seeds cannot be paired with a newly tuned reference fit.
        runs = load_runs()
        old_runs = runs[
            runs["window"].eq(window_name)
            & runs["model"].eq(model_name)
            & runs["feature_block"].eq(block)
        ]
        old_parts = list(
            prediction_path(window_name, block, model_name, REFERENCE_SEED).parent.glob(
                f"{window_name}__{block.lower()}__{model_name.lower()}__seed_*.csv"
            )
        )
        if not old_runs.empty or old_parts:
            raise RuntimeError(
                f"Seed refits exist without their selection: {window_name}/{block}/{model_name}."
            )
        return False
    if len(selected) != 1 or not has_predictions:
        raise RuntimeError(
            f"Incomplete selection for {window_name}/{block}/{model_name}; restore the matching saved files before resuming."
        )
    metadata = model_metadata(model_name, window_id, window_name, block)
    if (
        metadata["feature_names"] != list(feature_names)
        or metadata["target_col"] != cfg.TARGET_COL
        or metadata["best_params"] != json.loads(selected[0]["best_params"])
    ):
        raise RuntimeError(
            f"Saved selection contract changed: {window_name}/{block}/{model_name}."
        )
    if not (Path(metadata["metadata_file"]).parent / metadata["model_file"]).is_file():
        raise RuntimeError(
            f"Missing fitted model for {window_name}/{block}/{model_name}."
        )
    _, predictions = baseline(model_name, window_name, block)
    expected = test_rows[[cfg.HIVE_COL, cfg.TIME_COL, cfg.TARGET_COL]].rename(
        columns={cfg.TARGET_COL: "y_true"}
    )
    verify_test_rows(predictions, expected)
    return True


def baseline(
    model_name: str, window_name: str, block: str
) -> tuple[dict, pd.DataFrame]:
    """Load and verify the manuscript's existing seed-42 result."""
    metrics_file, predictions_file = original_output_files(model_name, window_name)
    metrics = pd.read_csv(metrics_file)
    metric = metrics[
        metrics["model"].eq(model_name)
        & metrics["feature_block"].eq(block)
        & metrics["window_name"].eq(window_name)
    ]
    if len(metric) != 1:
        raise RuntimeError(
            f"Cannot identify the baseline metric in {metrics_file}: "
            f"{window_name}/{block}/{model_name}."
        )

    predictions = pd.read_csv(predictions_file, low_memory=False)
    predictions = predictions[
        predictions["model"].eq(model_name)
        & predictions["feature_block"].eq(block)
        & predictions["window_name"].eq(window_name)
    ].copy()
    if predictions.empty:
        raise RuntimeError(
            f"Cannot identify baseline predictions in {predictions_file}: "
            f"{window_name}/{block}/{model_name}."
        )
    predictions[cfg.HIVE_COL] = predictions[cfg.HIVE_COL].astype("string").str.strip()
    predictions[cfg.TIME_COL] = pd.to_datetime(predictions[cfg.TIME_COL])
    validate_prediction_errors(predictions)

    calculated = {
        "test_RMSE": cfg.rmse(predictions["y_true"], predictions["y_pred"]),
        "test_MAE": float(predictions["abs_error"].mean()),
        "test_R2": float(
            1.0
            - predictions["squared_error"].sum()
            / ((predictions["y_true"] - predictions["y_true"].mean()) ** 2).sum()
        ),
    }
    row = metric.iloc[0]
    if len(predictions) != int(row["n_test"]):
        raise RuntimeError(f"Baseline observation count differs in {predictions_file}.")
    for name, value in calculated.items():
        if not np.isclose(
            value,
            float(row[name]),
            atol=BASELINE_METRIC_ATOL,
            rtol=0,
        ):
            raise RuntimeError(
                f"Baseline {name} does not reproduce the saved metric for "
                f"{window_name}/{block}/{model_name}."
            )

    run_row = {
        "window": window_name,
        "feature_block": block,
        "model": model_name,
        "seed": REFERENCE_SEED,
        "source": "existing_manuscript_fit",
        "rmse": float(row["test_RMSE"]),
        "mae": float(row["test_MAE"]),
        "r2": float(row["test_R2"]),
        "n_test": int(row["n_test"]),
        "fit_seconds": np.nan,
    }
    return run_row, predictions


# %% 4. Refit the selected model with one seed (no grid search)


def set_all_seeds(seed: int) -> None:
    """Seed every random source used by the stochastic pipelines."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def fit_tree_final(
    model_name: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    metadata: dict,
    seed: int,
) -> cfg.ModelResult:
    """Repeat a selected RF/XGBoost train+validation refit without tuning."""
    _, X_train, y_train = data.prepare_tabular(train, features)
    _, X_valid, y_valid = data.prepare_tabular(valid, features)
    test_rows, X_test, y_test = data.prepare_tabular(test, features)
    X_final = pd.concat([X_train, X_valid])
    y_final = pd.concat([y_train, y_valid])
    params = dict(metadata["best_params"])

    if model_name == "RandomForest":
        model = RandomForestRegressor(
            random_state=seed,
            n_jobs=cfg.N_JOBS,
            **params,
        )
    elif model_name == "XGBoost":
        params.pop("early_stopping_valid_RMSE", None)
        model = XGBRegressor(
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=cfg.N_JOBS,
            tree_method="hist",
            eval_metric="rmse",
            verbosity=0,
            **params,
        )
    else:
        raise ValueError(f"Unsupported tree model: {model_name}")

    model.fit(X_final, y_final)
    return cfg.ModelResult(
        test_rows=test_rows,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        p_train=model.predict(X_train),
        p_valid=model.predict(X_valid),
        p_test=model.predict(X_test),
        valid_rmse=float(metadata["selection_valid_rmse"]),
        best_params=metadata["best_params"],
        n_features=len(features),
        model=model,
    )


def fit_fnn_final(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    metadata: dict,
    seed: int,
    device: torch.device,
) -> cfg.ModelResult:
    """Repeat the current FNN train+validation final refit without tuning."""
    _, X_train, y_train = data.prepare_tabular(train, features)
    _, X_valid, y_valid = data.prepare_tabular(valid, features)
    test_rows, X_test, y_test = data.prepare_tabular(test, features)

    X_final = pd.concat([X_train, X_valid])
    y_final = pd.concat([y_train, y_valid])
    # Fit the final scalers on train + validation; the test set stays untouched.
    x_scaler = StandardScaler().fit(X_final)
    y_scaler = StandardScaler().fit(y_final.to_numpy().reshape(-1, 1))
    X_final_s = x_scaler.transform(X_final)
    y_final_s = y_scaler.transform(y_final.to_numpy().reshape(-1, 1)).ravel()

    params = dict(metadata["best_params"])
    params["epochs"] = max(1, int(params["best_epoch"]))
    set_all_seeds(seed)
    model = tabular._fit_fnn(X_final_s, y_final_s, params, device)
    model.x_scaler = x_scaler
    model.target_scaler = y_scaler

    def forecast(X: pd.DataFrame) -> np.ndarray:
        """Predict on the original target scale from unscaled tabular inputs."""
        scaled = tabular._torch_predict(model, x_scaler.transform(X), device)
        return y_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()

    return cfg.ModelResult(
        test_rows=test_rows,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        p_train=forecast(X_train),
        p_valid=forecast(X_valid),
        p_test=forecast(X_test),
        valid_rmse=float(metadata["selection_valid_rmse"]),
        best_params=metadata["best_params"],
        n_features=len(features),
        model=model,
    )


def fit_sequential_final(
    model_name: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    block: str,
    features: dict,
    metadata: dict,
    seed: int,
    device: torch.device,
) -> cfg.ModelResult:
    """Repeat the current sequential train+validation final refit without tuning."""
    train_rows, X_train, S_train, y_train, names = data.prepare_sequences(
        train, block, features
    )
    valid_rows, X_valid, S_valid, y_valid, _ = data.prepare_sequences(
        valid, block, features
    )
    test_rows, X_test, S_test, y_test, _ = data.prepare_sequences(test, block, features)

    X_final = np.vstack([X_train, X_valid])
    S_final = np.vstack([S_train, S_valid])
    y_final = np.concatenate([y_train, y_valid])
    # Scale temporal inputs, static coordinates and target separately.
    temporal_scaler = StandardScaler().fit(X_final.reshape(-1, X_final.shape[2]))
    static_scaler = StandardScaler().fit(S_final)
    target_scaler = StandardScaler().fit(y_final.reshape(-1, 1))

    X_final_s = data.scale_sequences(temporal_scaler, X_final)
    S_final_s = static_scaler.transform(S_final).astype("float32")
    y_final_s = target_scaler.transform(y_final.reshape(-1, 1)).ravel()
    params = dict(metadata["best_params"])
    params["epochs"] = max(1, int(params["best_epoch"]))

    set_all_seeds(seed)
    model = sequential._fit(
        model_name,
        X_final_s,
        S_final_s,
        y_final_s,
        params,
        device,
    )
    model.temporal_scaler = temporal_scaler
    model.static_scaler = static_scaler
    model.target_scaler = target_scaler

    def forecast(X: np.ndarray, S: np.ndarray) -> np.ndarray:
        """Scale the sequences, predict, and return values on the original target scale."""
        X_scaled = data.scale_sequences(temporal_scaler, X)
        S_scaled = static_scaler.transform(S).astype("float32")
        scaled = sequential.predict(model, X_scaled, device, S_scaled)
        return target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()

    return cfg.ModelResult(
        test_rows=test_rows,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        p_train=forecast(X_train, S_train),
        p_valid=forecast(X_valid, S_valid),
        p_test=forecast(X_test, S_test),
        valid_rmse=float(metadata["selection_valid_rmse"]),
        best_params=metadata["best_params"],
        n_features=len(names) + len(features["static"]),
        model=model,
    )


# %% 5. Assemble predictions and check the test observations


def prediction_frame(
    result: cfg.ModelResult,
    window_name: str,
    block: str,
    model_name: str,
    seed: int,
) -> pd.DataFrame:
    """Attach model/seed identifiers and errors to each test prediction."""
    frame = result.test_rows[
        [cfg.HIVE_COL, cfg.TIME_COL, "date", "hour", cfg.LAT_COL, cfg.LON_COL]
    ].copy()
    frame.insert(0, "seed", seed)
    frame.insert(0, "feature_block", block)
    frame.insert(0, "model", model_name)
    frame.insert(0, "window", window_name)
    frame["y_true"] = np.asarray(result.y_test)
    frame["y_pred"] = np.asarray(result.p_test)
    frame["error"] = frame["y_pred"] - frame["y_true"]
    frame["abs_error"] = frame["error"].abs()
    frame["squared_error"] = frame["error"] ** 2
    return frame


def prediction_path(window: str, block: str, model: str, seed: int) -> Path:
    """Give each window, information set, model and seed its own prediction file."""
    safe_block = block.lower()
    safe_model = model.lower()
    family = "tabular" if model in ALL_TABULAR_MODELS else "sequential"
    return PREDICTION_DIR / family / "prediction_parts" / f"{window}__{safe_block}__{safe_model}__seed_{seed}.csv"


def validate_prediction_errors(frame: pd.DataFrame) -> None:
    """Check that stored errors agree with the predictions and realized targets."""
    if frame.empty or frame.duplicated([cfg.HIVE_COL, cfg.TIME_COL]).any():
        raise RuntimeError(
            "Saved predictions are empty or contain duplicate forecast origins."
        )
    values = frame[["y_true", "y_pred", "error", "abs_error", "squared_error"]]
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise RuntimeError("Saved predictions contain non-finite values.")
    error = frame["y_pred"] - frame["y_true"]
    for name, expected in {
        "error": error,
        "abs_error": error.abs(),
        "squared_error": error**2,
    }.items():
        if not np.allclose(frame[name], expected, atol=BASELINE_METRIC_ATOL, rtol=1e-6):
            raise RuntimeError(f"Saved {name} does not match the forecasts.")


def verify_test_rows(new: pd.DataFrame, reference: pd.DataFrame) -> None:
    """Require identical hive-hour observations and targets across seed fits."""
    keys = [cfg.HIVE_COL, cfg.TIME_COL]
    left = new[keys + ["y_true"]].copy()
    right = reference[keys + ["y_true"]].copy()
    for frame in [left, right]:
        frame[cfg.HIVE_COL] = frame[cfg.HIVE_COL].astype("string").str.strip()
        frame[cfg.TIME_COL] = pd.to_datetime(frame[cfg.TIME_COL])
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise RuntimeError("Invalid or duplicate test forecast origins.")
    left = left.sort_values(keys).reset_index(drop=True)
    right = right.sort_values(keys).reset_index(drop=True)
    if len(left) != len(right) or not left[keys].equals(right[keys]):
        raise RuntimeError("A multi-seed fit does not use the manuscript test rows.")
    if not np.allclose(
        left["y_true"],
        right["y_true"],
        atol=BASELINE_METRIC_ATOL,
        rtol=0,
    ):
        raise RuntimeError("A multi-seed fit does not use the manuscript targets.")


# %% 6. Keep track of completed seed fits


def load_runs() -> pd.DataFrame:
    """Read the shared metric register, or create an empty register for a new run."""
    if RUNS_FILE.exists():
        runs = pd.read_csv(RUNS_FILE)
        if runs.duplicated(["window", "feature_block", "model", "seed"]).any():
            raise RuntimeError(f"Duplicate seed fits in {RUNS_FILE}.")
        return runs
    return pd.DataFrame(
        columns=[
            "window",
            "feature_block",
            "model",
            "seed",
            "source",
            "rmse",
            "mae",
            "r2",
            "n_test",
            "fit_seconds",
        ]
    )


def upsert_run(runs: pd.DataFrame, row: dict) -> pd.DataFrame:
    """Save one metric record, replacing only an existing record with the same key."""
    key = ["window", "feature_block", "model", "seed"]
    if not runs.empty:
        keep = np.ones(len(runs), dtype=bool)
        for column in key:
            keep &= runs[column].astype(str).eq(str(row[column])).to_numpy()
        runs = runs.loc[~keep].copy()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    runs = runs.sort_values(key).reset_index(drop=True)
    runs.to_csv(RUNS_FILE, index=False)
    return runs


def add_baseline(
    runs: pd.DataFrame,
    model_name: str,
    window_name: str,
    block: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Register seed 42 alongside the other seeds without refitting it."""
    row, predictions = baseline(model_name, window_name, block)
    path = prediction_path(window_name, block, model_name, REFERENCE_SEED)
    predictions = predictions.copy()
    predictions["window"] = window_name
    predictions["seed"] = REFERENCE_SEED
    columns = [
        "window",
        "model",
        "feature_block",
        "seed",
        cfg.HIVE_COL,
        cfg.TIME_COL,
        "date",
        "hour",
        cfg.LAT_COL,
        cfg.LON_COL,
        "y_true",
        "y_pred",
        "error",
        "abs_error",
        "squared_error",
    ]
    predictions = predictions[columns]
    if completed(runs, window_name, block, model_name, REFERENCE_SEED, predictions):
        saved = pd.read_csv(path, dtype={cfg.HIVE_COL: "string"})
        saved[cfg.HIVE_COL] = saved[cfg.HIVE_COL].str.strip()
        saved[cfg.TIME_COL] = pd.to_datetime(saved[cfg.TIME_COL])
        saved = saved.sort_values([cfg.HIVE_COL, cfg.TIME_COL])
        expected = predictions.sort_values([cfg.HIVE_COL, cfg.TIME_COL])
        if not np.allclose(saved["y_pred"], expected["y_pred"], atol=1e-12, rtol=0):
            raise RuntimeError(
                "Seed-42 predictions changed; do not mix new selections with older seed refits."
            )
        return runs, predictions
    predictions.to_csv(path, index=False)
    return upsert_run(runs, row), predictions


def completed(
    runs: pd.DataFrame,
    window: str,
    block: str,
    model: str,
    seed: int,
    reference: pd.DataFrame | None = None,
) -> bool:
    """Return True for a verified seed fit, False if absent; reject partial files."""
    rows = runs[
        runs["window"].eq(window)
        & runs["feature_block"].eq(block)
        & runs["model"].eq(model)
        & runs["seed"].eq(seed)
    ]
    path = prediction_path(window, block, model, seed)
    if rows.empty and not path.exists():
        return False
    if len(rows) != 1 or not path.exists():
        raise RuntimeError(
            f"Incomplete saved seed fit: {window}/{block}/{model}/seed={seed}. Restore its metric and prediction files together."
        )
    predictions = pd.read_csv(path, low_memory=False)
    validate_prediction_errors(predictions)
    for column, value in {
        "window": window,
        "feature_block": block,
        "model": model,
        "seed": seed,
    }.items():
        if not predictions[column].eq(value).all():
            raise RuntimeError(f"Wrong {column} in {path}.")
    if reference is not None:
        verify_test_rows(predictions, reference)
    metrics = {
        "rmse": cfg.rmse(predictions.y_true, predictions.y_pred),
        "mae": predictions.abs_error.mean(),
        "r2": 1
        - predictions.squared_error.sum()
        / ((predictions.y_true - predictions.y_true.mean()) ** 2).sum(),
    }
    if len(predictions) != int(rows.iloc[0].n_test) or any(
        not np.isclose(value, rows.iloc[0][key], atol=BASELINE_METRIC_ATOL, rtol=0)
        for key, value in metrics.items()
    ):
        raise RuntimeError(f"Saved metrics differ from predictions in {path}.")
    return True


# %% 7. Combine the seed results and write summary files


def write_summary(runs: pd.DataFrame) -> pd.DataFrame:
    """Summarize only groups containing all ten seeds, using the existing schema."""
    expected_seeds = set([REFERENCE_SEED] + ADDITIONAL_SEEDS)
    eligible = runs.groupby(["window", "feature_block", "model"]).filter(
        lambda group: set(group["seed"].astype(int)) == expected_seeds
    )
    if eligible.empty:
        return pd.DataFrame()

    summary = eligible.groupby(
        ["window", "feature_block", "model"], as_index=False
    ).agg(
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        rmse_min=("rmse", "min"),
        rmse_max=("rmse", "max"),
        mae_mean=("mae", "mean"),
        mae_sd=("mae", "std"),
        r2_mean=("r2", "mean"),
        r2_sd=("r2", "std"),
        n_seeds=("seed", "nunique"),
    )

    winner_rows = []
    for (window, block, seed), group in eligible.groupby(
        ["window", "feature_block", "seed"]
    ):
        if set(group["model"]) == set(MODELS):
            winner_rows.append(
                {
                    "window": window,
                    "feature_block": block,
                    "seed": int(seed),
                    "model": group.loc[group["rmse"].idxmin(), "model"],
                }
            )
    winners = pd.DataFrame(winner_rows)
    if not winners.empty:
        counts = (
            winners.groupby(["window", "feature_block", "model"])
            .size()
            .rename("seed_win_count")
            .reset_index()
        )
        summary = summary.merge(
            counts, on=["window", "feature_block", "model"], how="left"
        )
    else:
        summary["seed_win_count"] = 0
    summary["seed_win_count"] = summary["seed_win_count"].fillna(0).astype(int)
    summary.to_csv(OUT_DIR / "seed_summary.csv", index=False)
    write_latex(summary)
    return summary


def write_latex(summary: pd.DataFrame) -> None:
    """Write the auxiliary seed summaries; paper tables have separate exporters."""
    labels = {
        "RandomForest": "Random Forest",
        "XGBoost": "XGBoost",
        "FNN": "FNN",
        "LSTM": "LSTM",
        "TransformerEncoder": "Transformer Encoder",
    }
    all_tables = []
    for window in ["early", "mid", "late"]:
        subset = summary[summary["window"].eq(window)]
        subset = subset.groupby("model").filter(
            lambda group: set(group["feature_block"]) == set(BLOCKS)
        )
        if subset.empty:
            continue
        indexed = subset.set_index(["model", "feature_block"])

        best = {}
        for block in BLOCKS:
            block_rows = subset[subset["feature_block"].eq(block)]
            best[(block, "rmse")] = block_rows.loc[
                block_rows["rmse_mean"].idxmin(), "model"
            ]
            best[(block, "mae")] = block_rows.loc[
                block_rows["mae_mean"].idxmin(), "model"
            ]
            best[(block, "r2")] = block_rows.loc[
                block_rows["r2_mean"].idxmax(), "model"
            ]

        lines = [
            r"\begin{table}[H]",
            r"\centering\small",
            r"\setlength{\tabcolsep}{8pt}",
            r"\renewcommand{\arraystretch}{1.10}",
            r"\begin{tabular}{@{}llccc@{}}",
            r"\toprule",
            r"\textbf{Model} & \textbf{Information set} & \textbf{RMSE} & \textbf{MAE} & \boldmath$\mathbf{R^2}$ \\",
            r"\midrule",
        ]

        def cell(row, metric, model, block):
            """Format mean (sd); bold the best H+W model, underline the best H model."""
            value = f"{row[f'{metric}_mean']:.4f} ({row[f'{metric}_sd']:.4f})"
            if model != best[(block, metric)]:
                return value
            if block == "HIVE_PLUS_WEATHER":
                return rf"\textbf{{{value}}}"
            return rf"\underline{{{value}}}"

        for model in MODELS:
            if (model, "HIVE_CORE") not in indexed.index:
                continue
            hive = indexed.loc[(model, "HIVE_CORE")]
            weather = indexed.loc[(model, "HIVE_PLUS_WEATHER")]
            lines.append(
                rf"\multirow{{2}}{{*}}{{{labels[model]}}} & Hive only & "
                f"{cell(hive, 'rmse', model, 'HIVE_CORE')} & "
                f"{cell(hive, 'mae', model, 'HIVE_CORE')} & "
                f"{cell(hive, 'r2', model, 'HIVE_CORE')} \\\\"
            )
            lines.append(
                " & Hive + weather & "
                f"{cell(weather, 'rmse', model, 'HIVE_PLUS_WEATHER')} & "
                f"{cell(weather, 'mae', model, 'HIVE_PLUS_WEATHER')} & "
                f"{cell(weather, 'r2', model, 'HIVE_PLUS_WEATHER')} \\\\"
            )
            if model != MODELS[-1]:
                lines.append(r"\addlinespace[2pt]")
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                rf"\label{{tab:multiseed_{window}}}",
                r"\end{table}",
            ]
        )
        table_text = "\n".join(lines) + "\n"
        (OUT_DIR / f"seed_table_{window}.tex").write_text(table_text, encoding="utf-8")
        all_tables.append(table_text)

    (OUT_DIR / "seed_table.tex").write_text("\n".join(all_tables), encoding="utf-8")


def combine_prediction_parts() -> None:
    """Join the per-seed files while retaining the other families and windows."""
    # Preserve the original cross-family row order in the combined report.
    paths = sorted(
        (path for family in ("tabular", "sequential")
         for path in (PREDICTION_DIR / family / "prediction_parts").glob("*.csv")),
        key=lambda path: path.name,
    )
    if not paths:
        return
    pd.concat(
        [pd.read_csv(path, low_memory=False) for path in paths],
        ignore_index=True,
    ).to_csv(OUT_DIR / "seed_predictions.csv", index=False)
