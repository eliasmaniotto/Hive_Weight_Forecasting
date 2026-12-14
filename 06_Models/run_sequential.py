"""Select LSTM/TE settings once, then complete ten-seed final fits.

Each model uses seed 42 plus seeds 0 through 8, without repeating the
hyperparameter search. Complete saved fits are reused. Run this script
and run_tabular.py one at a time; TFT keeps its separate run_tft.py runner.
"""

import gc

import pandas as pd

import model_config as cfg
import model_data as data
import model_outputs as output
import model_multiseed as multiseed
import sequential_models as models


# -----------------------------
# User settings
# -----------------------------

WINDOW_SELECTION = "late"  # "early", "mid", "late", or "all"
RUN_MODE = "full"            # "debug" checks the pipeline with tiny grids
DEVICE = "auto"             # "auto", "cpu", or "cuda"
MODELS = ["LSTM", "TransformerEncoder"]


def main():
    if (not MODELS or len(set(MODELS)) != len(MODELS)
            or set(MODELS) - {"LSTM", "TransformerEncoder"}):
        raise ValueError(f"Unknown, empty or repeated sequential MODELS: {MODELS}")
    with multiseed.result_paths(RUN_MODE):
        device = models.setup_device(DEVICE)
        select_hyperparameters(device)
        multiseed.run_models(WINDOW_SELECTION, MODELS, device)


def select_hyperparameters(device):
    """Select settings and save the reference fit only for missing cases."""
    features = data.sequential_features()
    windows, run_label = cfg.select_windows(WINDOW_SELECTION)
    batch_size = 64 if device.type == "cuda" else 256

    print("=" * 90)
    print("Sequential 4-hour bee-activity forecasting experiment")
    print(f"Windows: {run_label} | mode: {RUN_MODE} | device: {device}")
    print(f"Lookback: {cfg.SEQUENCE_LENGTH} hours, t-24 through t")
    print(f"Models: {MODELS}")
    print(f"Inputs: {cfg.INPUT_DIR}")
    print(f"Selection outputs: {multiseed.SEQUENTIAL_RESULTS}/run_<window>")
    print("\nFeature blocks:")
    for block in ["HIVE_CORE", "HIVE_PLUS_WEATHER"]:
        temporal = data.sequence_variables(block, features)
        print(
            f" - {block}: {len(temporal)} temporal channels x "
            f"{cfg.SEQUENCE_LENGTH} hours; {len(features['static'])} static inputs"
        )
        print("   temporal: " + ", ".join(temporal))
        print("   static: " + ", ".join(features["static"]))

    for window_id, window_name, window in windows:
        out_dir = multiseed.result_dir(MODELS[0], window_name)
        metric_rows, prediction_rows = multiseed.load_selection_rows(MODELS[0], window_name)
        train, valid, test = data.load_sequence_periods(
            window_id, window_name, window
        )
        train_start, valid_start, test_start, test_end = window
        origin_counts = [int(frame[data.ORIGIN_COL].eq(1).sum()) for frame in [train, valid, test]]
        print("\n" + "=" * 90)
        print(
            f"Window {window_name} ({window_id:02d}) | forecast origins: "
            f"train={origin_counts[0]:,}, valid={origin_counts[1]:,}, test={origin_counts[2]:,}"
        )
        print(
            f"Long context rows: train={len(train):,}, "
            f"valid={len(valid):,}, test={len(test):,}"
        )
        print({
            "train_start": str(train_start.date()),
            "train_end": str((valid_start - pd.Timedelta(days=1)).date()),
            "valid_start": str(valid_start.date()),
            "valid_end": str((test_start - pd.Timedelta(days=1)).date()),
            "test_start": str(test_start.date()),
            "test_end": str(test_end.date()),
        })

        for model_name in MODELS:
            for block in ["HIVE_CORE", "HIVE_PLUS_WEATHER"]:
                feature_names = data.sequence_variables(block, features) + features["static"]
                test_rows = data.prepare_sequences(test, block, features)[0]
                if multiseed.selection_is_saved(
                    model_name, window_id, window_name, block, feature_names, test_rows
                ):
                    print(f"  REUSE selection {window_name}/{block}/{model_name}")
                    continue
                models.clear_memory(device)
                result = models.run_model(
                    model_name,
                    train,
                    valid,
                    test,
                    block,
                    features,
                    RUN_MODE,
                    device,
                    batch_size,
                )
                output.add_result(
                    metric_rows,
                    prediction_rows,
                    model_name,
                    block,
                    window_id,
                    window_name,
                    window,
                    result,
                )
                saved = output.save_model(
                    out_dir,
                    "sequential",
                    window_id,
                    window_name,
                    model_name,
                    block,
                    feature_names,
                    result,
                )
                print(f"  Saved fitted model: {saved}")
                output.save_tables(
                    out_dir, "sequential", metric_rows, prediction_rows,
                    configuration(features, device, out_dir),
                )
                del result
                models.clear_memory(device)
                gc.collect()


def configuration(features, device, out_dir):
    return [
        {"setting": "window_selection", "value": str(WINDOW_SELECTION)},
        {"setting": "run_mode", "value": RUN_MODE},
        {"setting": "target_col", "value": cfg.TARGET_COL},
        {"setting": "forecast_hours", "value": str(cfg.FORECAST_HOURS)},
        {"setting": "lookback_grid", "value": str([cfg.SEQUENCE_LENGTH])},
        {"setting": "device", "value": str(device)},
        {"setting": "prepared_input_folder", "value": str(cfg.INPUT_DIR)},
        {"setting": "saved_model_folder", "value": str(out_dir / "saved_models")},
        {"setting": "sequence_hive_temporal_vars", "value": ", ".join(features["hive"])},
        {"setting": "sequence_static_vars", "value": ", ".join(features["static"])},
        {"setting": "sequence_weather_vars", "value": ", ".join(features["weather"])},
        {
            "setting": "temporal_and_static_scaling",
            "value": "training only for selection; train+validation for final refit",
        },
        {"setting": "incomplete_history_handling", "value": "drop origins missing any t-24,...,t input"},
        {"setting": "reference_seed", "value": multiseed.REFERENCE_SEED},
        {"setting": "additional_stochastic_seeds", "value": str(multiseed.ADDITIONAL_SEEDS)},
    ]


if __name__ == "__main__":
    main()
