"""Select tabular models once, then complete their ten-seed final fits.

LR and EN are deterministic single fits. RF, XGB and FNN use seed 42 plus
seeds 0 through 8, without repeating hyperparameter selection. Complete
saved fits are reused; run this script and run_sequential.py one at a time.
"""

import gc

import pandas as pd

import model_config as cfg
import model_data as data
import model_outputs as output
import model_multiseed as multiseed
import sequential_models as neural
from tabular_models import RUNNERS


# -----------------------------
# User settings
# -----------------------------

WINDOW_SELECTION = "late"  # "early", "mid", "late", or "all"
RUN_MODE = "full"            # "debug" checks the pipeline with tiny grids
DEVICE = "auto"             # FNN only: "auto", "cpu", or "cuda"

MODELS = [
    "LinearRegression",
    "ElasticNet",
    "RandomForest",
    "XGBoost",
    "FNN",
]


def main():
    if not MODELS or len(set(MODELS)) != len(MODELS) or set(MODELS) - set(RUNNERS):
        raise ValueError(f"Unknown, empty or repeated tabular MODELS: {MODELS}")
    with multiseed.result_paths(RUN_MODE):
        device = neural.setup_device(DEVICE)
        select_hyperparameters(device)
        multiseed.run_models(WINDOW_SELECTION, MODELS, device)


def select_hyperparameters(device):
    """Select settings and save the reference fit only for missing cases."""
    features = data.tabular_features()
    windows, run_label = cfg.select_windows(WINDOW_SELECTION)
    batch_size = 512 if device.type == "cuda" else 256

    print("=" * 90)
    print("Tabular 4-hour bee-activity forecasting experiment")
    print(f"Windows: {run_label} | mode: {RUN_MODE} | FNN device: {device}")
    print(f"Models: {MODELS}")
    print(f"Inputs: {cfg.INPUT_DIR}")
    print(f"Selection outputs: {multiseed.TABULAR_RESULTS}/run_<window>")
    print("\nFeature blocks:")
    for block, columns in features["blocks"].items():
        print(f" - {block}: {len(columns)} regressors")
        print("   " + ", ".join(columns))

    for window_id, window_name, window in windows:
        out_dir = multiseed.result_dir(MODELS[0], window_name)
        metric_rows, prediction_rows = multiseed.load_selection_rows(MODELS[0], window_name)
        train, valid, test = data.load_tabular_periods(
            window_id, window_name, window
        )
        train_start, valid_start, test_start, test_end = window
        print("\n" + "=" * 90)
        print(
            f"Window {window_name} ({window_id:02d}) | "
            f"train={len(train):,}, valid={len(valid):,}, test={len(test):,}"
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
            for block, columns in features["blocks"].items():
                test_rows, _, _ = data.prepare_tabular(test, columns)
                if multiseed.selection_is_saved(
                    model_name, window_id, window_name, block, columns, test_rows
                ):
                    print(f"  REUSE selection {window_name}/{block}/{model_name}")
                    continue
                neural.clear_memory(device)
                result = RUNNERS[model_name](
                    train,
                    valid,
                    test,
                    block,
                    columns,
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
                    "tabular",
                    window_id,
                    window_name,
                    model_name,
                    block,
                    columns,
                    result,
                )
                print(f"  Saved fitted model: {saved}")
                output.save_tables(
                    out_dir, "tabular", metric_rows, prediction_rows,
                    configuration(features, device, out_dir),
                )
                del result
                neural.clear_memory(device)
                gc.collect()


def configuration(features, device, out_dir):
    return [
        {"setting": "window_selection", "value": str(WINDOW_SELECTION)},
        {"setting": "run_mode", "value": RUN_MODE},
        {"setting": "target_col", "value": cfg.TARGET_COL},
        {"setting": "forecast_hours", "value": str(cfg.FORECAST_HOURS)},
        {"setting": "device_for_fnn", "value": str(device)},
        {"setting": "prepared_input_folder", "value": str(cfg.INPUT_DIR)},
        {"setting": "saved_model_folder", "value": str(out_dir / "saved_models")},
        {"setting": "tabular_hive_base", "value": ", ".join(features["hive"])},
        {"setting": "tabular_weather_base", "value": ", ".join(features["weather"])},
        {"setting": "hive_regimes", "value": ", ".join(features["hive_regimes"])},
        {"setting": "weather_regimes", "value": ", ".join(features["weather_regimes"])},
        {"setting": "reference_seed", "value": multiseed.REFERENCE_SEED},
        {"setting": "additional_stochastic_seeds", "value": str(multiseed.ADDITIONAL_SEEDS)},
    ]


if __name__ == "__main__":
    main()
