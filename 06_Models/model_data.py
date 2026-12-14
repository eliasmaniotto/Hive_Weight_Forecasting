"""Read prepared model inputs and build tabular or sequential samples."""

import numpy as np
import pandas as pd

import model_config as cfg


TABULAR_FEATURE_FILE = cfg.INPUT_DIR / "tabular_model_features.csv"
SEQUENCE_FEATURE_FILE = cfg.INPUT_DIR / "sequential_model_features.csv"
ORIGIN_COL = "is_sequence_origin"

FORBIDDEN_FEATURES = {
    "future_delta_w_h1",
    "future_delta_w_h2",
    "future_delta_w_h3",
    "future_delta_w_h4",
    cfg.TARGET_COL,
}

EXPECTED_TABULAR_WEATHER = [
    "temp_c_mean_4h",
    "rain_mm_sum_4h",
    "solar_wm2_sum_4h",
    "dewpoint_c_mean_4h",
    "pressure_change_4h",
]
EXPECTED_SEQUENCE_HIVE = ["delta_w", "abs_delta_w", "hour_sin", "hour_cos"]
EXPECTED_SEQUENCE_STATIC = [cfg.LAT_COL, cfg.LON_COL]
EXPECTED_SEQUENCE_WEATHER = [
    "temp_c",
    "rain_mm",
    "solar_wm2",
    "dewpoint_c",
    "surface_pressure_hpa",
]


def _feature_groups(path):
    table = pd.read_csv(path)
    if not {"model_group", "feature"}.issubset(table.columns):
        raise RuntimeError(f"Malformed feature dictionary: {path}")
    table = table.dropna(subset=["model_group", "feature"])
    return {
        group: list(dict.fromkeys(rows["feature"].tolist()))
        for group, rows in table.groupby("model_group", sort=False)
    }


def tabular_features():
    """Return the two final tabular feature blocks and their components."""
    groups = _feature_groups(TABULAR_FEATURE_FILE)
    needed = [
        "TABULAR_HIVE",
        "TABULAR_WEATHER",
        "TABULAR_HIVE_REGIMES",
        "TABULAR_WEATHER_REGIMES",
    ]
    missing = [name for name in needed if name not in groups]
    if missing:
        raise RuntimeError(f"Missing tabular feature groups: {missing}")
    if groups["TABULAR_WEATHER"] != EXPECTED_TABULAR_WEATHER:
        raise RuntimeError("The tabular weather feature contract has changed.")

    hive = groups["TABULAR_HIVE"]
    weather = groups["TABULAR_WEATHER"]
    hive_regimes = groups["TABULAR_HIVE_REGIMES"]
    weather_regimes = groups["TABULAR_WEATHER_REGIMES"]
    return {
        "blocks": {
            "HIVE_CORE": hive + hive_regimes,
            "HIVE_PLUS_WEATHER": hive + weather + hive_regimes + weather_regimes,
        },
        "hive": hive,
        "weather": weather,
        "hive_regimes": hive_regimes,
        "weather_regimes": weather_regimes,
    }


def sequential_features():
    """Return direct hourly channels and the two static hive coordinates."""
    groups = _feature_groups(SEQUENCE_FEATURE_FILE)
    hive = groups.get("SEQUENTIAL_HIVE", [])
    static = groups.get("STATIC_HIVE", [])
    weather = groups.get("SEQUENTIAL_WEATHER", [])
    if hive != EXPECTED_SEQUENCE_HIVE:
        raise RuntimeError(f"Unexpected sequential hive variables: {hive}")
    if static != EXPECTED_SEQUENCE_STATIC:
        raise RuntimeError(f"Unexpected sequential static variables: {static}")
    if weather != EXPECTED_SEQUENCE_WEATHER:
        raise RuntimeError(f"Unexpected sequential weather variables: {weather}")
    return {"hive": hive, "static": static, "weather": weather}


def _period_paths(family, window_name):
    folder = cfg.INPUT_DIR / window_name
    return {
        "train": folder / f"{family}_train.csv",
        "validation": folder / f"{family}_validation.csv",
        "test": folder / f"{family}_test.csv",
    }


def load_tabular_periods(window_id, window_name, window):
    """Load the three already-split tabular CSV files for one window."""
    output = {}
    for sample, path in _period_paths("tabular", window_name).items():
        if not path.exists():
            raise FileNotFoundError(f"Missing prepared tabular input: {path}")
        frame = pd.read_csv(path, low_memory=False)
        required = [
            cfg.HIVE_COL,
            cfg.TIME_COL,
            "date",
            "hour",
            cfg.LAT_COL,
            cfg.LON_COL,
            cfg.TARGET_COL,
            "target_n_future_hours",
            "target_end_hour",
            "window_id",
            "window_name",
            "sample",
        ]
        missing = [column for column in required if column not in frame]
        if missing:
            raise RuntimeError(f"{path} is missing columns: {missing}")

        frame[cfg.HIVE_COL] = frame[cfg.HIVE_COL].astype("string").str.strip()
        frame[cfg.TIME_COL] = pd.to_datetime(frame[cfg.TIME_COL], errors="coerce")
        frame["split_date"] = frame[cfg.TIME_COL].dt.normalize()
        frame[cfg.TARGET_COL] = pd.to_numeric(frame[cfg.TARGET_COL], errors="coerce")
        frame = frame[frame["hour"].isin(cfg.FORECAST_HOURS)].dropna(
            subset=[cfg.TARGET_COL]
        )

        if frame.duplicated([cfg.HIVE_COL, cfg.TIME_COL]).any():
            raise RuntimeError(f"{path} has duplicate hive-hour rows.")
        if not frame["target_n_future_hours"].eq(cfg.HORIZON_HOURS).all():
            raise RuntimeError(f"{path} contains incomplete targets.")
        if int(frame["target_end_hour"].max()) != cfg.LAST_TARGET_HOUR:
            raise RuntimeError(f"{path} does not end targets at 19:00.")
        if frame["window_id"].dropna().unique().tolist() != [window_id]:
            raise RuntimeError(f"{path} has the wrong window id.")
        if frame["window_name"].dropna().tolist()[0] != window_name:
            raise RuntimeError(f"{path} has the wrong window name.")
        if frame["sample"].dropna().tolist()[0] != sample:
            raise RuntimeError(f"{path} has the wrong sample label.")
        train_start, valid_start, test_start, test_end = window
        bounds = {
            "train": (train_start, valid_start, False),
            "validation": (valid_start, test_start, False),
            "test": (test_start, test_end, True),
        }
        start, end, inclusive = bounds[sample]
        inside = frame["split_date"].between(start, end, inclusive="both" if inclusive else "left")
        if frame.empty or not inside.all():
            raise RuntimeError(f"{path} violates its chronological boundaries.")
        output[sample] = frame

    return output["train"], output["validation"], output["test"]


def load_sequence_periods(window_id, window_name, window):
    """Load long hourly panels; tensors are deliberately not stored in CSV."""
    output = {}
    for sample, path in _period_paths("sequential", window_name).items():
        if not path.exists():
            raise FileNotFoundError(f"Missing prepared sequential input: {path}")
        frame = pd.read_csv(path, low_memory=False)
        required = [
            cfg.HIVE_COL,
            cfg.TIME_COL,
            "date",
            "hour",
            cfg.LAT_COL,
            cfg.LON_COL,
            cfg.TARGET_COL,
            ORIGIN_COL,
            "window_id",
            "window_name",
            "sample",
        ]
        missing = [column for column in required if column not in frame]
        if missing:
            raise RuntimeError(f"{path} is missing columns: {missing}")
        if any("_seq_lag" in column for column in frame):
            raise RuntimeError("Sequential CSV files must remain ordinary long panels.")

        frame[cfg.HIVE_COL] = frame[cfg.HIVE_COL].astype("string").str.strip()
        frame[cfg.TIME_COL] = pd.to_datetime(frame[cfg.TIME_COL], errors="coerce")
        frame[cfg.TARGET_COL] = pd.to_numeric(frame[cfg.TARGET_COL], errors="coerce")
        frame[ORIGIN_COL] = pd.to_numeric(frame[ORIGIN_COL], errors="coerce")
        frame = frame.dropna(subset=[cfg.HIVE_COL, cfg.TIME_COL])
        frame = frame.sort_values([cfg.HIVE_COL, cfg.TIME_COL]).reset_index(drop=True)
        if frame.duplicated([cfg.HIVE_COL, cfg.TIME_COL]).any():
            raise RuntimeError(f"{path} has duplicate hive-hour rows.")
        if frame["window_id"].dropna().unique().tolist() != [window_id]:
            raise RuntimeError(f"{path} has the wrong window id.")
        if frame["window_name"].dropna().tolist()[0] != window_name:
            raise RuntimeError(f"{path} has the wrong window name.")
        if frame["sample"].dropna().tolist()[0] != sample:
            raise RuntimeError(f"{path} has the wrong sample label.")
        train_start, valid_start, test_start, test_end = window
        bounds = {
            "train": (train_start, valid_start, False),
            "validation": (valid_start, test_start, False),
            "test": (test_start, test_end, True),
        }
        origins = frame[frame[ORIGIN_COL].eq(1) & frame[cfg.TARGET_COL].notna()]
        origin_dates = origins[cfg.TIME_COL].dt.normalize()
        start, end, inclusive = bounds[sample]
        inside = origin_dates.between(start, end, inclusive="both" if inclusive else "left")
        if origins.empty or not inside.all():
            raise RuntimeError(f"{path} violates its forecast-origin boundaries.")
        output[sample] = frame

    return output["train"], output["validation"], output["test"]


def prepare_tabular(frame, features):
    """Return identifiers, numeric X, and y after complete-case filtering."""
    forbidden = sorted(set(features) & FORBIDDEN_FEATURES)
    if forbidden:
        raise RuntimeError(f"Forbidden future/target regressors: {forbidden}")
    identifiers = [
        cfg.HIVE_COL,
        cfg.TIME_COL,
        "date",
        "hour",
        cfg.LAT_COL,
        cfg.LON_COL,
        cfg.TARGET_COL,
    ]
    keep = list(dict.fromkeys(identifiers + features))
    missing = [column for column in keep if column not in frame]
    if missing:
        raise RuntimeError(f"Missing tabular columns: {missing}")

    work = frame[keep].copy()
    for column in features + [cfg.TARGET_COL]:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan).dropna(
        subset=features + [cfg.TARGET_COL]
    )
    return work, work[features].astype(float), work[cfg.TARGET_COL].astype(float)


def sequence_variables(block, feature_definitions):
    if block == "HIVE_CORE":
        return feature_definitions["hive"]
    if block == "HIVE_PLUS_WEATHER":
        return feature_definitions["hive"] + feature_definitions["weather"]
    raise ValueError(f"Unknown feature block: {block}")


def prepare_sequences(frame, block, feature_definitions):
    """Build [observations, t-24...t, channels] arrays in memory."""
    temporal = sequence_variables(block, feature_definitions)
    static = feature_definitions["static"]
    identifiers = [
        cfg.HIVE_COL,
        cfg.TIME_COL,
        "date",
        "hour",
        cfg.LAT_COL,
        cfg.LON_COL,
        cfg.TARGET_COL,
        ORIGIN_COL,
    ]
    keep = list(dict.fromkeys(identifiers + temporal + static))
    missing = [column for column in keep if column not in frame]
    if missing:
        raise RuntimeError(f"Long sequential panel is missing: {missing}")

    work = frame[keep].copy()
    for column in temporal + static + [cfg.TARGET_COL, ORIGIN_COL]:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.sort_values([cfg.HIVE_COL, cfg.TIME_COL]).reset_index(drop=True)
    origins = np.flatnonzero(
        (work[ORIGIN_COL].eq(1) & work[cfg.TARGET_COL].notna()).to_numpy()
    )
    if not len(origins):
        raise RuntimeError("The sequential panel has no forecast origins.")

    groups = work.groupby(cfg.HIVE_COL, sort=False)
    channels = []
    for variable in temporal:
        history = []
        for lag in range(cfg.SEQUENCE_LENGTH - 1, -1, -1):
            if lag == 0:
                values = work[variable]
            else:
                past_time = groups[cfg.TIME_COL].shift(lag)
                exact = work[cfg.TIME_COL].sub(past_time).eq(pd.Timedelta(hours=lag))
                values = groups[variable].shift(lag).where(exact)
            history.append(values.to_numpy(dtype="float32")[origins])
        channels.append(np.column_stack(history)[:, :, None])

    X_temporal = np.concatenate(channels, axis=2)
    rows = work.iloc[origins].copy().reset_index(drop=True)
    X_static = rows[static].to_numpy(dtype="float32")
    y = rows[cfg.TARGET_COL].to_numpy(dtype="float32")
    complete = (
        np.isfinite(X_temporal).all(axis=(1, 2))
        & np.isfinite(X_static).all(axis=1)
        & np.isfinite(y)
    )
    rows = rows.loc[complete].reset_index(drop=True)
    rows.attrs["dropped_incomplete_histories"] = int((~complete).sum())
    return rows, X_temporal[complete], X_static[complete], y[complete], temporal


def scale_sequences(scaler, X):
    shape = X.shape
    return scaler.transform(X.reshape(-1, shape[2])).reshape(shape).astype("float32")
