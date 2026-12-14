"""Feature groups and small utilities for grouped permutation importance.

The main script contains the analysis workflow. This file contains only the
interpretation contract:

* which model inputs belong to each human-readable feature group;
* which observations are allowed to exchange values;
* how a frozen tabular or sequential model produces predictions.

Keeping this list separate makes it easy to audit exactly what is permuted.
"""

import numpy as np
import pandas as pd

import model_config as cfg
import sequential_models as neural


# Temporal groups move across days within hive and origin hour. Geography
# moves across observations at the same origin hour, allowing other hives.
WEATHER_GROUPS = [
    "Thermal and moisture",
    "Rainfall",
    "Solar radiation",
    "Surface pressure",
]
HIVE_DETAIL_GROUPS = [
    "Hive dynamics",
    "Signed changes",
    "Absolute activity",
    "Geography",
]

# Related tabular columns move together. This retains their internal
# relationships while breaking their relationship with the target.
TABULAR_GROUPS = {
    "Hive dynamics": [
        "delta_w",
        "delta_w_l1",
        "delta_w_l2",
        "delta_w_l3",
        "delta_w_l24",
        "target_same_hour_l1d",
        "recent_abs_delta_sum_4h",
        "day_delta_sum_since_7",
        "day_abs_delta_sum_since_7",
        "rolling_high_recent_activity_regime",
        "rolling_low_recent_activity_regime",
        "recent_net_gain_regime",
        "recent_net_loss_regime",
    ],
    "Signed changes": [
        "delta_w",
        "delta_w_l1",
        "delta_w_l2",
        "delta_w_l3",
        "delta_w_l24",
        "target_same_hour_l1d",
        "day_delta_sum_since_7",
        "recent_net_gain_regime",
        "recent_net_loss_regime",
    ],
    "Absolute activity": [
        "recent_abs_delta_sum_4h",
        "day_abs_delta_sum_since_7",
        "rolling_high_recent_activity_regime",
        "rolling_low_recent_activity_regime",
    ],
    "All weather": [
        "temp_c_mean_4h",
        "weather_temp_good_range_regime",
        "rain_mm_sum_4h",
        "weather_dry_regime",
        "solar_wm2_sum_4h",
        "weather_solar_good_range_regime",
        "dewpoint_c_mean_4h",
        "pressure_change_4h",
    ],
    "Thermal and moisture": [
        "temp_c_mean_4h",
        "weather_temp_good_range_regime",
        "dewpoint_c_mean_4h",
    ],
    "Rainfall": ["rain_mm_sum_4h", "weather_dry_regime"],
    "Solar radiation": [
        "solar_wm2_sum_4h",
        "weather_solar_good_range_regime",
    ],
    "Surface pressure": ["pressure_change_4h"],
    "Geography": [cfg.LAT_COL, cfg.LON_COL],
}

# A sequential entry names channels, not individual lags. The main script
# therefore moves the entire 25-hour channel from one observation to another.
SEQUENCE_GROUPS = {
    "Hive dynamics": {"temporal": ["delta_w", "abs_delta_w"]},
    "Signed changes": {"temporal": ["delta_w"]},
    "Absolute activity": {"temporal": ["abs_delta_w"]},
    "All weather": {
        "temporal": [
            "temp_c",
            "rain_mm",
            "solar_wm2",
            "dewpoint_c",
            "surface_pressure_hpa",
        ]
    },
    "Thermal and moisture": {"temporal": ["temp_c", "dewpoint_c"]},
    "Rainfall": {"temporal": ["rain_mm"]},
    "Solar radiation": {"temporal": ["solar_wm2"]},
    "Surface pressure": {"temporal": ["surface_pressure_hpa"]},
    "Geography": {"static": [cfg.LAT_COL, cfg.LON_COL]},
}


def groups_for(block: str) -> list[str]:
    """List the groups available under one information set."""
    groups = list(HIVE_DETAIL_GROUPS)
    if block == "HIVE_PLUS_WEATHER":
        groups += ["All weather"] + WEATHER_GROUPS
    return list(dict.fromkeys(groups))


def validate_groups(block: str, available, sequential: bool = False) -> None:
    """Fail when the interpretation contract diverges from model inputs."""
    available = set(available)
    definitions = SEQUENCE_GROUPS if sequential else TABULAR_GROUPS
    for group in groups_for(block):
        definition = definitions[group]
        names = (
            definition.get("temporal", []) + definition.get("static", [])
            if sequential
            else definition
        )
        missing = sorted(set(names) - available)
        if missing:
            raise RuntimeError(
                f"Permutation group {group!r} is missing model inputs: {missing}."
            )


def donor_order(rows: pd.DataFrame, scheme: str, seed: int):
    """Create a no-fixed-point cyclic donor order within allowed groups."""
    if scheme == "same_hour":
        keys = ["hour"]
    elif scheme == "within_hive_hour":
        keys = [cfg.HIVE_COL, "hour"]
    else:
        raise ValueError(f"Unknown permutation scheme: {scheme}")

    rng = np.random.default_rng(seed)
    order = np.arange(len(rows))
    movable = np.zeros(len(rows), dtype=bool)
    for positions in rows.groupby(keys, sort=False, observed=True).indices.values():
        positions = np.asarray(positions, dtype=int)
        if len(positions) < 2:
            continue
        shift = int(rng.integers(1, len(positions)))
        order[positions] = np.roll(positions, shift)
        movable[positions] = True
    return order, movable


def predict_tabular(model_name: str, model, X, device) -> np.ndarray:
    """Predict with a frozen tabular model and its fitted preprocessing."""
    if model_name != "FNN":
        return np.asarray(model.predict(X), dtype=float)
    for name in ("x_scaler", "target_scaler"):
        if not hasattr(model, name):
            raise RuntimeError(f"Saved FNN is missing fitted object {name!r}.")
    X_scaled = model.x_scaler.transform(X)
    prediction = neural.predict(model, X_scaled, device)
    return model.target_scaler.inverse_transform(
        prediction.reshape(-1, 1)
    ).ravel()


def predict_sequence_scaled(model, X_scaled, S_scaled, device) -> np.ndarray:
    """Predict from sequence inputs transformed by the saved scalers."""
    prediction = neural.predict(model, X_scaled, device, S_scaled)
    return model.target_scaler.inverse_transform(
        prediction.reshape(-1, 1)
    ).ravel()


def display_model_name(model_name: str) -> str:
    return {
        "RandomForest": "Random Forest",
        "TransformerEncoder": "Transformer Encoder",
        "TemporalFusionTransformer": "Temporal Fusion Transformer",
    }.get(model_name, model_name)
