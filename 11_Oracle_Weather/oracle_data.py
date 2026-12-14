"""Load oracle inputs and the original HW settings without changing either.

For TE/TFT, each split contains historical inputs X [N,25,9], static location
S [N,2], future summaries F [N,5], and the four-hour target y [N]. Rows are
paired by hive_id and forecast-origin timestamp, never by assumed CSV order.
"""

import hashlib
import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import model_config as cfg
import model_data as data

# Saved-fit verification lives alongside the model loaders.
import oracle_source_history as source_history


BLOCK = "HIVE_PLUS_WEATHER"
SEEDS = (42, 0, 1, 2, 3, 4, 5, 6, 7, 8)
MODELS = {"XGB": "XGBoost", "TE": "TransformerEncoder", "TFT": "TemporalFusionTransformer"}
KEYS = ["hive_id", "ts_hour"]
FUTURE = [
    "oracle_temp_c_mean_next4h",
    "oracle_rain_mm_sum_next4h",
    "oracle_solar_wm2_sum_next4h",
    "oracle_dewpoint_c_mean_next4h",
    "oracle_pressure_change_next4h",
]
INDICATORS = [
    "oracle_weather_dry_regime_next4h",
    "oracle_weather_solar_good_range_regime_next4h",
    "oracle_weather_temp_good_range_regime_next4h",
]


@lru_cache(maxsize=256)
def _hash_unchanged_file(path, size, modified_ns):
    """Cache a raw file hash until its size or modification time changes."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_hash(path):
    """Return the actual file hash; readability compatibility is checked separately."""
    path = Path(path).resolve()
    stat = path.stat()
    return _hash_unchanged_file(str(path), stat.st_size, stat.st_mtime_ns)


def load_json(path):
    """Read a saved configuration, contract or metric file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_hashes(entries, root=None):
    """Check exact data/artifact bytes, including legacy relocated paths."""
    for filename, expected in entries.items():
        path = source_history.resolve_path(filename, root)
        if file_hash(path) != expected:
            raise ValueError(f"Changed dataset source or output: {path}")


def dataset_builder(root):
    """Load the single standalone dataset script without executing its main block."""
    path = Path(root) / "04_Model_Inputs/02_Create_oracle_information_set_4h.py"
    spec = importlib.util.spec_from_file_location("oracle_dataset_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_indicator_dataset(root):
    """Verify the final 33-predictor XGB inputs; do not reconstruct them here."""
    root = Path(root).resolve()
    folder = root / "04_Model_Inputs/oracle_weather_indicators"
    manifest = load_json(folder / "manifest.json")
    if manifest["experiment"] != "oracle_weather_tabular_indicators_v2":
        raise ValueError("Not an oracle weather indicator dataset")
    verify_hashes(manifest["source_sha256"], root)
    verify_hashes(manifest["output_sha256"], root)
    source_history.verify_code(manifest["code_sha256"], root=root)
    contract = load_json(folder / "feature_contract.json")
    if contract["future_features"] != FUTURE + INDICATORS or len(contract["oracle_features"]) != 33:
        raise ValueError("Expected 25 historical plus eight future tabular features")
    return folder, contract


def verify_dataset(root):
    """Check the five-summary dataset against its saved input/output hashes."""
    folder = root / "04_Model_Inputs" / "oracle_weather"
    manifest = load_json(folder / "manifest.json")
    if manifest["experiment"] != "oracle_weather_t_plus_1_to_4_v1":
        raise ValueError("Unexpected oracle dataset experiment")
    for base, entries in ((root, manifest["source_sha256"]), (folder, manifest["output_sha256"])):
        for relative, expected in entries.items():
            path = (base / relative).resolve()
            if not path.is_relative_to(base.resolve()) or file_hash(path) != expected:
                raise ValueError(
                    f"Dataset source/output changed: {path}. Rebuild the oracle dataset."
                )
    contract = load_json(folder / "feature_contract.json")
    if contract["future_features"] != FUTURE or contract["target"] != cfg.TARGET_COL:
        raise ValueError("Unexpected future feature or target definition")
    return folder, contract


def normalize_keys(frame):
    """Normalize identifiers and reject missing, repeated or non-hourly keys."""
    frame = frame.copy()
    frame["hive_id"] = frame.hive_id.astype("string").str.strip()
    frame["ts_hour"] = pd.to_datetime(frame.ts_hour, errors="raise")
    if frame[KEYS].isna().any().any() or frame.hive_id.eq("").any() or frame.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate hive-origin keys")
    if not frame.ts_hour.eq(frame.ts_hour.dt.floor("h")).all():
        raise ValueError("Forecast timestamps are not hourly")
    return frame


def align_to(rows, source, value_names):
    """Reorder another table to these origins, refusing any missing/extra keys."""
    rows, source = normalize_keys(rows), normalize_keys(source)
    if len(rows) != len(source):
        raise ValueError("Forecast sample sizes differ")
    aligned = rows[KEYS].merge(
        source, on=KEYS, how="left", sort=False, validate="one_to_one", indicator=True
    )
    if not aligned._merge.eq("both").all():
        raise ValueError("Forecast identifiers differ")
    for name in value_names:
        if not np.isfinite(aligned[name].to_numpy(float)).all():
            raise ValueError(f"Non-finite aligned values: {name}")
    return aligned.drop(columns="_merge")


def future_for_rows(rows, source):
    """Align five future summaries to sequence samples, checking target/location."""
    source = align_to(rows, source, FUTURE + [cfg.TARGET_COL, cfg.LAT_COL, cfg.LON_COL])
    for name in [cfg.TARGET_COL, cfg.LAT_COL, cfg.LON_COL]:
        if not np.allclose(rows[name], source[name], atol=1e-10, rtol=0):
            raise ValueError(f"Sequential/future-input mismatch: {name}")
    return source[FUTURE].to_numpy(dtype="float32")


def saved_setup(root, window, short):
    """Recover the selected HW settings and fixed fitting budget for one model.

    TFT stores selection.json separately; TE/XGB store best_params in their
    saved-model metadata. These are read here, not selected or tuned again.
    """
    models = root / "06_Models"
    if short == "TFT":
        folder = models / "results/tft" / window / BLOCK
        path = folder / "selection.json"
        selection, contract = load_json(path), load_json(folder / "run_contract.json")
        if contract["debug"] or contract["signature"] != selection["signature"]:
            raise ValueError("TFT selection is debug or its signature does not match")
        if contract["loss"] != "SmoothL1Loss(beta=1)":
            raise ValueError("Unexpected baseline TFT loss")
        for seed in SEEDS:
            run = load_json(folder / f"seed_{seed}_metrics.json")
            if (
                run["epochs"] != selection["best_epoch"]
                or run["seed"] != seed
                or run["batch_size"] != contract["batch_size"]
                or run["window"] != window
                or run["feature_block"] != BLOCK
                or run["signature"] != selection["signature"]
            ):
                raise ValueError(f"Inconsistent baseline TFT seed metadata: {window}/{seed}")
        return {
            "model": MODELS[short],
            "short": short,
            "window": window,
            "source": str(path),
            "selected_params": selection["params"],
            "epochs": int(selection["best_epoch"]),
            "batch": int(contract["batch_size"]),
            "weight_decay": float(contract["weight_decay"]),
            "baseline_signature": selection["signature"],
            "source_files": [str(path), str(folder / "run_contract.json")]
            + [str(folder / f"seed_{seed}_metrics.json") for seed in SEEDS],
        }
    family = "tabular" if short == "XGB" else "sequential"
    folder = models / f"results/{family}" / f"run_{window}" / "saved_models"
    matches = [(path, load_json(path)) for path in folder.glob("*.json")]
    matches = [
        (path, m)
        for path, m in matches
        if m.get("model") == MODELS[short]
        and m.get("window_name") == window
        and m.get("feature_block") == BLOCK
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one baseline H+W configuration: {window}/{short}")
    path, meta = matches[0]
    p = meta["best_params"]
    expected = (
        data.tabular_features()["blocks"][BLOCK]
        if short == "XGB"
        else data.sequence_variables(BLOCK, data.sequential_features())
        + data.EXPECTED_SEQUENCE_STATIC
    )
    if meta["feature_names"] != expected or meta["target_col"] != cfg.TARGET_COL:
        raise ValueError("Baseline feature ordering/target contract changed")
    return {
        "model": MODELS[short],
        "short": short,
        "window": window,
        "source": str(path),
        "source_files": [str(path)],
        "selected_params": p,
        "feature_names": meta["feature_names"],
        "epochs": None if short == "XGB" else int(p["best_epoch"]),
        "batch": None if short == "XGB" else int(p["batch"]),
        "weight_decay": None if short == "XGB" else float(p["weight_decay"]),
    }


def baseline_predictions(root, shorts):
    """Read ten-seed HW forecasts, indexed by (window, full model name, seed)."""
    tables, files = {}, []
    groups = [
        (
            root / "06_Models/results/seed_predictions.csv",
            [MODELS[s] for s in shorts if s != "TFT"],
        )
    ]
    if "TFT" in shorts:
        groups.append(
            (root / "06_Models/results/tft/seed_predictions.csv", [MODELS["TFT"]])
        )
    for path, models in groups:
        if not models:
            continue
        pieces = []
        # Filter large saved prediction files in chunks; retain only HW cases.
        for chunk in pd.read_csv(
            path,
            dtype={"hive_id": "string"},
            chunksize=100000,
            usecols=[
                "window",
                "model",
                "feature_block",
                "seed",
                *KEYS,
                "date",
                "hour",
                "latitude",
                "longitude",
                "y_true",
                "y_pred",
            ],
        ):
            pieces.append(chunk.loc[chunk.model.isin(models) & chunk.feature_block.eq(BLOCK)])
        frame = pd.concat(pieces, ignore_index=True)
        expected = {(w, m, s) for w in cfg.WINDOWS for m in models for s in SEEDS}
        if set(frame[["window", "model", "seed"]].itertuples(index=False, name=None)) != expected:
            raise ValueError(f"Incomplete ten-seed baseline predictions: {path}")
        for key, group in frame.groupby(["window", "model", "seed"]):
            tables[key] = normalize_keys(group)
        files.append(path)
    return tables, files


def check_baseline(rows, y, reference):
    """Require identical test keys, targets, coordinates and date/hour labels."""
    aligned = align_to(rows, reference, ["y_true", "y_pred", "latitude", "longitude"])
    if not np.allclose(y, aligned.y_true, atol=1e-6, rtol=0):
        raise ValueError("Baseline and oracle realized targets differ")
    for name in ["latitude", "longitude"]:
        if not np.allclose(rows[name], aligned[name], atol=1e-6, rtol=0):
            raise ValueError(f"Baseline and oracle {name} differ")
    if not np.array_equal(rows.hour, aligned.hour) or not np.array_equal(
        pd.to_datetime(rows.date), pd.to_datetime(aligned.date)
    ):
        raise ValueError("Baseline and oracle date/hour labels differ")
    if rows.ts_hour.nunique() != 98:
        raise ValueError("Expected exactly 98 test date-hour groups")
    return aligned


def load_window(root, oracle_folder, window):
    """Return train/validation/test arrays using unchanged HW history and target.

    Future summaries are aligned to the sequence sample order. This helper's
    tabular view has five summaries; the current XGB runner loads its separate
    indicator-extended dataset instead.
    """
    index = list(cfg.WINDOWS).index(window)
    originals = data.load_tabular_periods(index, window, cfg.WINDOWS[window])
    sequences = data.load_sequence_periods(index, window, cfg.WINDOWS[window])
    features = data.sequential_features()
    names = data.tabular_features()["blocks"][BLOCK]
    splits = []
    for split, original, sequence in zip(("train", "validation", "test"), originals, sequences):
        tab = normalize_keys(
            pd.read_csv(
                oracle_folder / window / f"tabular_{split}.csv", dtype={"hive_id": "string"}
            )
        )
        original = align_to(tab, original, names + [cfg.TARGET_COL])
        if not np.allclose(
            tab[names + [cfg.TARGET_COL]], original[names + [cfg.TARGET_COL]], rtol=0, atol=1e-10
        ):
            raise ValueError("Historical predictors or targets changed in the oracle table")
        if not np.isfinite(tab[names + FUTURE + [cfg.TARGET_COL]].to_numpy(float)).all():
            raise ValueError("Non-finite tabular oracle data")
        # Reuse the main pipeline's sequence construction, including static inputs.
        rows, X, S, y, temporal_names = data.prepare_sequences(sequence, BLOCK, features)
        if rows.attrs.get("dropped_incomplete_histories", 0) or len(rows) != len(tab):
            raise ValueError("Sequential construction dropped observations")
        future_source = normalize_keys(
            pd.read_csv(
                oracle_folder / window / f"future_inputs_{split}.csv", dtype={"hive_id": "string"}
            )
        )
        future = future_for_rows(rows, future_source)
        ordered_tab = align_to(rows, tab, names + FUTURE + [cfg.TARGET_COL])
        if not np.array_equal(future, ordered_tab[FUTURE].to_numpy(dtype="float32")):
            raise ValueError("Tabular and sequential future inputs differ")
        if not np.allclose(y, ordered_tab[cfg.TARGET_COL], atol=1e-6, rtol=0):
            raise ValueError("Tabular and sequential targets differ")
        # All arrays in this split now describe the same ordered forecast samples.
        splits.append(
            {
                "rows": rows,
                "X": X,
                "S": S,
                "F": future,
                "y": y,
                "tabular": ordered_tab[names + FUTURE].astype(float),
                "tabular_y": ordered_tab[cfg.TARGET_COL].to_numpy(dtype=float),
            }
        )
    return splits, temporal_names, list(features["static"]), names + FUTURE
