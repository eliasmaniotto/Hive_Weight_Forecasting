"""Compare the current attention models with the same models without attention.

The no-attention version replaces learned attention weights with an unweighted
mean of the same 25 encoded hourly states. Information sets, inputs, selected
hyperparameters, splits, scaling, optimizer, loss, epochs, seeds, static
branch, and regression head are unchanged. Existing attention predictions are
reused; only the no-attention variants are fitted.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS_DIR = ROOT / "06_Models"
sys.path.insert(0, str(MODELS_DIR))

import model_config as cfg
import model_data as data
import sequential_models as sequential


MODELS = ("LSTM", "TransformerEncoder")
BLOCKS = ("HIVE_CORE", "HIVE_PLUS_WEATHER")
SEEDS = (42, 0, 1, 2, 3, 4, 5, 6, 7, 8)

ATTENTION_PREDICTIONS = (
    MODELS_DIR / "results" / "seed_predictions.csv"
)
OUT_DIR = HERE / "attention_ablation"
PARTS_DIR = OUT_DIR / "prediction_parts"
RUNS_FILE = OUT_DIR / "no_attention_runs.csv"

RUN_COLUMNS = [
    "window",
    "feature_block",
    "model",
    "pooling",
    "seed",
    "rmse",
    "mae",
    "r2",
    "n_test",
    "fit_seconds",
]
KEY_COLUMNS = ["hive_id", "ts_hour", "date", "hour"]


def parse_args() -> argparse.Namespace:
    """Command-line options: windows, models, information sets, seeds, device, output folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window", choices=("early", "mid", "late", "all"), default="all"
    )
    parser.add_argument(
        "--model", choices=("LSTM", "TransformerEncoder", "all"), default="all"
    )
    parser.add_argument(
        "--block",
        choices=("HIVE_CORE", "HIVE_PLUS_WEATHER", "all"),
        default="all",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--seeds",
        default="all",
        help="Comma-separated seeds or 'all'. Defaults to the manuscript's ten seeds.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Use two epochs and a separate debug output folder.",
    )
    return parser.parse_args()


def selected(values: tuple[str, ...], requested: str) -> list[str]:
    """Return all values, or only the one requested."""
    return list(values) if requested == "all" else [requested]


def selected_seeds(value: str) -> list[int]:
    """Parse --seeds ('all' or a comma-separated list of known seeds)."""
    if value == "all":
        return list(SEEDS)
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("--seeds must contain distinct integer values.")
    unknown = set(seeds) - set(SEEDS)
    if unknown:
        raise ValueError(f"Seeds not available in attention results: {sorted(unknown)}")
    return seeds


def set_all_seeds(seed: int) -> None:
    """Seed Python, NumPy and PyTorch; make CUDA deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def clear_memory(device: torch.device) -> None:
    """Free GPU cache and run the garbage collector."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()


class NoAttentionLSTM(nn.Module):
    """LSTM using an unweighted mean instead of learned attention weights."""

    def __init__(self, input_dim: int, static_dim: int, params: dict):
        """LSTM layers, static-input encoder and regression head (no attention)."""
        super().__init__()
        if input_dim not in sequential.TEMPORAL_DIMS:
            raise ValueError(f"Unexpected temporal dimension: {input_dim}")
        if static_dim != sequential.STATIC_DIM:
            raise ValueError(f"Unexpected static dimension: {static_dim}")
        self.lstm = nn.LSTM(
            input_dim,
            params["hidden"],
            num_layers=params["num_layers"],
            dropout=params["dropout"] if params["num_layers"] > 1 else 0.0,
            batch_first=True,
        )
        self.static_encoder = sequential.make_static_encoder()
        self.head = sequential.make_regression_head(params["hidden"])

    def forward(
        self, sequence_input: torch.Tensor, static_input: torch.Tensor
    ) -> torch.Tensor:
        """Average the hourly LSTM states, add the static encoding, predict."""
        hourly_states, _ = self.lstm(sequence_input)
        temporal_state = hourly_states.mean(dim=1)
        static_state = self.static_encoder(static_input)
        combined = torch.cat([temporal_state, static_state], dim=1)
        return self.head(combined).squeeze(-1)


class NoAttentionTransformer(nn.Module):
    """Transformer using an unweighted mean instead of learned attention."""

    def __init__(self, input_dim: int, static_dim: int, params: dict):
        """Input projection, positional encoding, Transformer encoder, static encoder and head."""
        super().__init__()
        if input_dim not in sequential.TEMPORAL_DIMS:
            raise ValueError(f"Unexpected temporal dimension: {input_dim}")
        if static_dim != sequential.STATIC_DIM:
            raise ValueError(f"Unexpected static dimension: {static_dim}")
        d_model = params["d_model"]
        self.input_projection = nn.Linear(input_dim, d_model)
        self.register_buffer(
            "positional_encoding",
            sequential.sinusoidal_positions(cfg.SEQUENCE_LENGTH, d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=params["nhead"],
            dim_feedforward=2 * d_model,
            dropout=params["dropout"],
            activation="relu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.static_encoder = sequential.make_static_encoder()
        self.head = sequential.make_regression_head(d_model)

    def forward(
        self, sequence_input: torch.Tensor, static_input: torch.Tensor
    ) -> torch.Tensor:
        """Average the encoded hours, add the static encoding, predict."""
        sequence = torch.relu(self.input_projection(sequence_input))
        sequence = self.encoder(sequence + self.positional_encoding)
        temporal_state = sequence.mean(dim=1)
        static_state = self.static_encoder(static_input)
        combined = torch.cat([temporal_state, static_state], dim=1)
        return self.head(combined).squeeze(-1)


def build_model(
    model_name: str,
    temporal_dim: int,
    static_dim: int,
    params: dict,
) -> nn.Module:
    """Create the no-attention LSTM or Transformer for the given input sizes."""
    if model_name == "LSTM":
        return NoAttentionLSTM(temporal_dim, static_dim, params)
    if model_name == "TransformerEncoder":
        return NoAttentionTransformer(temporal_dim, static_dim, params)
    raise ValueError(f"Unsupported model: {model_name}")


def fit_model(
    model_name: str,
    X: np.ndarray,
    S: np.ndarray,
    y: np.ndarray,
    params: dict,
    seed: int,
    device: torch.device,
) -> nn.Module:
    """Train one no-attention model for the saved number of epochs; return it."""
    set_all_seeds(seed)
    model = build_model(model_name, X.shape[2], S.shape[1], params).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    loss_fn = nn.SmoothL1Loss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(S, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        ),
        batch_size=params["batch"],
        shuffle=True,
        pin_memory=device.type == "cuda",
    )

    for _ in range(int(params["epochs"])):
        model.train()
        for batch_x, batch_s, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_s = batch_s.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x, batch_s), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model


def predict(
    model: nn.Module,
    X: np.ndarray,
    S: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Predict (scaled) targets with the model in evaluation mode."""
    model.eval()
    with torch.no_grad():
        temporal = torch.tensor(X, dtype=torch.float32).to(device)
        static = torch.tensor(S, dtype=torch.float32).to(device)
        return model(temporal, static).detach().cpu().numpy()


def model_metadata(
    model_name: str,
    window_id: int,
    window_name: str,
    block: str,
) -> dict:
    """Read the saved hyperparameters of the attention model for this window/block/model."""
    folder = (
        MODELS_DIR
        / "results/sequential"
        / f"run_{window_name}"
        / "saved_models"
    )
    matches = []
    for path in folder.glob("*.json"):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if (
            metadata.get("model") == model_name
            and metadata.get("feature_block") == block
            and int(metadata.get("window")) == window_id
            and metadata.get("window_name") == window_name
        ):
            matches.append(metadata)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one saved setup for {window_name}/{block}/{model_name}; "
            f"found {len(matches)}."
        )
    return matches[0]


def part_path(
    window: str,
    block: str,
    model: str,
    seed: int,
    parts_dir: Path = PARTS_DIR,
) -> Path:
    """File of the predictions of one window/block/model/seed."""
    name = f"{window}__{block.lower()}__{model.lower()}__seed_{seed}.csv"
    return parts_dir / name


def load_runs(path: Path) -> pd.DataFrame:
    """Read the run log, or return an empty one."""
    if not path.exists():
        return pd.DataFrame(columns=RUN_COLUMNS)
    return pd.read_csv(path)


def completed(
    runs: pd.DataFrame,
    window: str,
    block: str,
    model: str,
    seed: int,
    parts_dir: Path,
) -> bool:
    """True if this run is in the log and its prediction file exists (skip it on resume)."""
    if runs.empty or not part_path(
        window, block, model, seed, parts_dir
    ).exists():
        return False
    mask = (
        runs["window"].eq(window)
        & runs["feature_block"].eq(block)
        & runs["model"].eq(model)
        & runs["pooling"].eq("no_attention")
        & runs["seed"].eq(seed)
    )
    return bool(mask.any())


def upsert_run(runs: pd.DataFrame, row: dict) -> pd.DataFrame:
    """Replace or add the log row of one run."""
    if runs.empty:
        return pd.DataFrame([row])
    mask = (
        runs["window"].eq(row["window"])
        & runs["feature_block"].eq(row["feature_block"])
        & runs["model"].eq(row["model"])
        & runs["pooling"].eq(row["pooling"])
        & runs["seed"].eq(row["seed"])
    )
    runs = runs.loc[~mask]
    return pd.concat([runs, pd.DataFrame([row])], ignore_index=True)


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """RMSE, MAE and R2 of a set of predictions."""
    error = y_pred - y_true
    squared = error**2
    denominator = ((y_true - y_true.mean()) ** 2).sum()
    return {
        "rmse": float(np.sqrt(squared.mean())),
        "mae": float(np.abs(error).mean()),
        "r2": float(1.0 - squared.sum() / denominator),
    }


def reference_rows(
    attention: pd.DataFrame,
    window: str,
    block: str,
    model: str,
    seed: int,
) -> pd.DataFrame:
    """Test rows of the matching attention run, used to check alignment."""
    rows = attention[
        attention["window"].eq(window)
        & attention["feature_block"].eq(block)
        & attention["model"].eq(model)
        & attention["seed"].eq(seed)
    ].copy()
    if rows.empty:
        raise RuntimeError(
            f"Missing attention predictions: {window}/{block}/{model}/seed={seed}"
        )
    rows["hive_id"] = rows["hive_id"].astype("string").str.strip()
    rows["ts_hour"] = pd.to_datetime(rows["ts_hour"])
    return rows.sort_values(KEY_COLUMNS).reset_index(drop=True)


def verify_alignment(predictions: pd.DataFrame, reference: pd.DataFrame) -> None:
    """Require the same test rows and targets as the attention run."""
    left = predictions.copy()
    left["hive_id"] = left["hive_id"].astype("string").str.strip()
    left["ts_hour"] = pd.to_datetime(left["ts_hour"])
    left = left.sort_values(KEY_COLUMNS).reset_index(drop=True)
    if len(left) != len(reference):
        raise RuntimeError("Test-row count differs from the attention run.")
    if not left[KEY_COLUMNS].equals(reference[KEY_COLUMNS]):
        raise RuntimeError("Test identifiers differ from the attention run.")
    # Existing predictions were serialized from float32 tensors to CSV.
    if not np.allclose(left["y_true"], reference["y_true"], atol=1e-6, rtol=0):
        raise RuntimeError("Realized targets differ from the attention run.")


def fit_without_attention(
    model_name: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    block: str,
    feature_definitions: dict,
    metadata: dict,
    seed: int,
    device: torch.device,
    debug: bool,
) -> tuple[pd.DataFrame, dict]:
    """Scale inputs, train one no-attention model and return its test predictions and metrics."""
    _, X_train, S_train, y_train, names = data.prepare_sequences(
        train, block, feature_definitions
    )
    _, X_valid, S_valid, y_valid, _ = data.prepare_sequences(
        valid, block, feature_definitions
    )
    test_rows, X_test, S_test, y_test, _ = data.prepare_sequences(
        test, block, feature_definitions
    )
    expected_features = list(
        data.sequence_variables(block, feature_definitions)
    ) + list(feature_definitions["static"])
    if metadata["feature_names"] != expected_features:
        raise RuntimeError(f"Feature contract changed for {model_name}/{block}.")

    X_final = np.vstack([X_train, X_valid])
    S_final = np.vstack([S_train, S_valid])
    y_final = np.concatenate([y_train, y_valid])
    temporal_scaler = StandardScaler().fit(
        X_final.reshape(-1, X_final.shape[2])
    )
    static_scaler = StandardScaler().fit(S_final)
    target_scaler = StandardScaler().fit(y_final.reshape(-1, 1))

    X_final_s = data.scale_sequences(temporal_scaler, X_final)
    X_test_s = data.scale_sequences(temporal_scaler, X_test)
    S_final_s = static_scaler.transform(S_final).astype("float32")
    S_test_s = static_scaler.transform(S_test).astype("float32")
    y_final_s = target_scaler.transform(y_final.reshape(-1, 1)).ravel()

    params = dict(metadata["best_params"])
    params["epochs"] = 2 if debug else max(1, int(params["best_epoch"]))
    started = time.perf_counter()
    model = fit_model(
        model_name,
        X_final_s,
        S_final_s,
        y_final_s,
        params,
        seed,
        device,
    )
    scaled = predict(model, X_test_s, S_test_s, device)
    y_pred = target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()
    elapsed = time.perf_counter() - started

    columns = [
        cfg.HIVE_COL,
        cfg.TIME_COL,
        "date",
        "hour",
        cfg.LAT_COL,
        cfg.LON_COL,
    ]
    frame = test_rows[columns].copy()
    frame.insert(0, "seed", seed)
    frame.insert(0, "pooling", "no_attention")
    frame.insert(0, "feature_block", block)
    frame.insert(0, "model", model_name)
    frame["y_true"] = y_test
    frame["y_pred"] = y_pred
    frame["error"] = y_pred - y_test
    frame["abs_error"] = np.abs(frame["error"])
    frame["squared_error"] = frame["error"] ** 2

    metrics = score(y_test, y_pred)
    metrics.update(
        {
            "pooling": "no_attention",
            "seed": seed,
            "n_test": len(y_test),
            "fit_seconds": elapsed,
            "n_features": len(names) + len(feature_definitions["static"]),
        }
    )
    del model
    clear_memory(device)
    return frame, metrics


def metrics_from_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Recompute the metrics of every run from the saved predictions."""
    rows = []
    group_columns = ["window", "feature_block", "model", "pooling", "seed"]
    for key, group in frame.groupby(group_columns, sort=False):
        values = score(group["y_true"].to_numpy(), group["y_pred"].to_numpy())
        rows.append(
            dict(
                zip(group_columns, key),
                **values,
                n_test=len(group),
            )
        )
    return pd.DataFrame(rows)


def write_outputs(attention: pd.DataFrame, output_dir: Path) -> None:
    """Merge all prediction files and write predictions, metrics and comparison tables."""
    paths = sorted((output_dir / "prediction_parts").glob("*.csv"))
    if not paths:
        return
    no_attention_predictions = pd.concat(
        [pd.read_csv(path, low_memory=False) for path in paths],
        ignore_index=True,
    )
    no_attention_predictions.insert(
        0, "window", no_attention_predictions.pop("window")
    )
    no_attention_predictions.to_csv(
        output_dir / "no_attention_predictions.csv", index=False
    )

    attention = attention[
        attention["model"].isin(MODELS)
        & attention["feature_block"].isin(BLOCKS)
    ].copy()
    paired_keys = no_attention_predictions[
        ["window", "feature_block", "model", "seed"]
    ].drop_duplicates()
    attention = attention.merge(
        paired_keys,
        on=["window", "feature_block", "model", "seed"],
        how="inner",
        validate="many_to_one",
    )
    attention["pooling"] = "attention"
    attention_metrics = metrics_from_predictions(attention)
    no_attention_metrics = metrics_from_predictions(no_attention_predictions)
    runs = pd.concat(
        [attention_metrics, no_attention_metrics], ignore_index=True
    )

    summary = (
        runs.groupby(["window", "feature_block", "model", "pooling"], sort=False)
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_sd=("rmse", "std"),
            mae_mean=("mae", "mean"),
            mae_sd=("mae", "std"),
            r2_mean=("r2", "mean"),
            r2_sd=("r2", "std"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "attention_ablation_summary.csv", index=False)

    wide = runs.pivot(
        index=["window", "feature_block", "model", "seed"],
        columns="pooling",
        values=["rmse", "mae", "r2"],
    )
    wide.columns = [f"{metric}_{pooling}" for metric, pooling in wide.columns]
    wide = wide.reset_index()
    for metric in ("rmse", "mae"):
        wide[f"{metric}_no_attention_minus_attention"] = (
            wide[f"{metric}_no_attention"] - wide[f"{metric}_attention"]
        )
    wide["r2_attention_minus_no_attention"] = (
        wide["r2_attention"] - wide["r2_no_attention"]
    )
    wide["attention_lower_rmse"] = (
        wide["rmse_attention"] < wide["rmse_no_attention"]
    )
    wide.to_csv(output_dir / "attention_ablation_paired_seeds.csv", index=False)

    paired = (
        wide.groupby(["window", "feature_block", "model"], sort=False)
        .agg(
            rmse_attention=("rmse_attention", "mean"),
            rmse_no_attention=("rmse_no_attention", "mean"),
            rmse_difference=("rmse_no_attention_minus_attention", "mean"),
            mae_attention=("mae_attention", "mean"),
            mae_no_attention=("mae_no_attention", "mean"),
            r2_attention=("r2_attention", "mean"),
            r2_no_attention=("r2_no_attention", "mean"),
            attention_wins=("attention_lower_rmse", "sum"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    paired.to_csv(output_dir / "attention_ablation_comparison.csv", index=False)
    write_latex_table(paired, output_dir / "table_attention_ablation.tex")


def write_latex_table(results: pd.DataFrame, path: Path) -> None:
    """Write the LaTeX table comparing attention and mean pooling."""
    labels = {"LSTM": "LSTM", "TransformerEncoder": "Transformer Encoder"}
    blocks = {"HIVE_CORE": "H", "HIVE_PLUS_WEATHER": "H+W"}
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}lllrrrr@{}}",
        r"\toprule",
        r"Window & Set & Model & Attention RMSE & No-attention RMSE & $\Delta$RMSE & Wins \\",
        r"\midrule",
    ]
    for window_number, window in enumerate(("early", "mid", "late")):
        subset = results[results["window"].eq(window)]
        if subset.empty:
            continue
        for _, row in subset.sort_values(["model", "feature_block"]).iterrows():
            lines.append(
                f"{window.capitalize()} & {blocks[row.feature_block]} & "
                f"{labels[row.model]} & {row.rmse_attention:.4f} & "
                f"{row.rmse_no_attention:.4f} & {row.rmse_difference:+.4f} & "
                f"{int(row.attention_wins)}/{int(row.n_seeds)} \\\\"
            )
        if window_number < 2:
            lines.append(r"\addlinespace")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\label{tab:attention_ablation}",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Fit every requested window/model/block/seed that is not done yet, then write the outputs."""
    args = parse_args()
    models = selected(MODELS, args.model)
    blocks = selected(BLOCKS, args.block)
    seeds = selected_seeds(args.seeds)
    windows, run_label = cfg.select_windows(args.window)
    device = sequential.setup_device(args.device)
    feature_definitions = data.sequential_features()
    attention = pd.read_csv(ATTENTION_PREDICTIONS, low_memory=False)

    output_dir = OUT_DIR if not args.debug else HERE / "attention_ablation_debug"
    parts_dir = output_dir / "prediction_parts"
    runs_file = output_dir / "no_attention_runs.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(runs_file)
    print("=" * 88)
    print("Attention ablation: current attention versus no attention")
    print(f"Windows: {run_label} | models: {models} | blocks: {blocks}")
    print(f"Seeds: {seeds} | device: {device} | debug: {args.debug}")
    print(f"Outputs: {output_dir}")

    for window_id, window_name, window in windows:
        train, valid, test = data.load_sequence_periods(
            window_id, window_name, window
        )
        for model_name in models:
            for block in blocks:
                metadata = model_metadata(
                    model_name, window_id, window_name, block
                )
                for seed in seeds:
                    if completed(
                        runs,
                        window_name,
                        block,
                        model_name,
                        seed,
                        parts_dir,
                    ):
                        print(
                            f"SKIP {window_name}/{block}/{model_name}/seed={seed}"
                        )
                        continue
                    print(
                        f"FIT  {window_name}/{block}/{model_name}/seed={seed}"
                    )
                    frame, metrics = fit_without_attention(
                        model_name,
                        train,
                        valid,
                        test,
                        block,
                        feature_definitions,
                        metadata,
                        seed,
                        device,
                        args.debug,
                    )
                    frame.insert(0, "window", window_name)
                    reference = reference_rows(
                        attention, window_name, block, model_name, seed
                    )
                    verify_alignment(frame, reference)
                    frame.to_csv(
                        part_path(
                            window_name,
                            block,
                            model_name,
                            seed,
                            parts_dir,
                        ),
                        index=False,
                    )
                    row = {
                        "window": window_name,
                        "feature_block": block,
                        "model": model_name,
                        **{name: metrics[name] for name in RUN_COLUMNS if name in metrics},
                    }
                    row["pooling"] = "no_attention"
                    runs = upsert_run(runs, row)
                    runs[RUN_COLUMNS].to_csv(runs_file, index=False)
                    print(
                        f"     RMSE={metrics['rmse']:.4f} | "
                        f"MAE={metrics['mae']:.4f} | "
                        f"R2={metrics['r2']:.4f} | "
                        f"{metrics['fit_seconds']:.1f}s"
                    )

    write_outputs(attention, output_dir)
    print(f"\nSaved attention-ablation outputs in: {output_dir}")


if __name__ == "__main__":
    main()
