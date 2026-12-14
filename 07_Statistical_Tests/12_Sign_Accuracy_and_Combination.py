"""Sign accuracy of all forecasts and an equal-weight TE + XGBoost combination.

Presentation-only: reads saved out-of-sample forecasts and model inputs; no model is
fitted. Answers two optional analyses requested for Section 7:

1. Sign accuracy. For every model, window and information set, the share of forecast
   origins at which the forecast has the sign of the realised four-hour change. It is
   computed per seed and averaged across the ten seeds. Origins with a realised change of
   exactly zero have no sign and are excluded; a forecast of exactly zero counts as wrong.
   The seasonal naive (y_{i,t-24}) and the share of positive realised changes are
   reported as baselines. The script also recomputes the shares quoted in the text for
   the window leaders (76, 79 and 66 percent) under the possible definitions and says
   which one reproduces them.

2. Combination. The equal-weight average of the Transformer Encoder and XGBoost
   forecasts, formed seed by seed (seed s of TE with seed s of XGBoost), with RMSE and
   MAE averaged across seeds, next to the two components. If the saved results contain
   validation RMSE, the script also reports which tabular and which sequential model
   validation selects in each window, so the pair can be justified without using the
   test samples.

Reads
  06_Models/results/seed_predictions.csv, 06_Models/results/tft/seed_predictions.csv
  06_Models/results/tabular/run_<window>/tabular_test_predictions_4h.csv   (LR, EN)
  04_Model_Inputs/<window>/tabular_test.csv                               (seasonal naive)
  06_Models/results/seed_runs.csv, 06_Models/results/tft/seed_runs.csv and
  06_Models/results/tabular/run_<window>/tabular_metrics_by_window_4h.csv (validation, optional)
Writes 07_Statistical_Tests/sign_accuracy_and_combination/
Usage: python 12_Sign_Accuracy_and_Combination.py [--root PATH_TO_Codes] [--output DIR]
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


WINDOWS = ("early", "mid", "late")
BLOCKS = {"HIVE_CORE": "H", "HIVE_PLUS_WEATHER": "HW"}
MODELS = {
    "LinearRegression": "Linear Regression", "ElasticNet": "Elastic Net",
    "RandomForest": "Random Forest", "XGBoost": "XGBoost", "FNN": "FNN",
    "LSTM": "LSTM", "TransformerEncoder": "Transformer Encoder",
    "TemporalFusionTransformer": "TFT",
}
DETERMINISTIC = {"LinearRegression", "ElasticNet"}
TABULAR = ("LinearRegression", "ElasticNet", "RandomForest", "XGBoost", "FNN")
SEQUENTIAL = ("LSTM", "TransformerEncoder", "TemporalFusionTransformer")
SEEDS = {42, 0, 1, 2, 3, 4, 5, 6, 7, 8}
HIVE, TIME = "hive_id", "ts_hour"
KEYS = [HIVE, TIME]
TARGET_COL = "y_delta_w_sum_h4_central_9_15_until19"
SEASONAL_COL = "target_same_hour_l1d"
PAIR = ("TransformerEncoder", "XGBoost")

# Shares of correct sign quoted in the text for the window leaders (after Figure 5).
LEADERS = {"early": ("TransformerEncoder", "HIVE_PLUS_WEATHER"),
           "mid": ("TransformerEncoder", "HIVE_CORE"),
           "late": ("XGBoost", "HIVE_PLUS_WEATHER")}
TEXT_SIGN_PCT = {"early": 76, "mid": 79, "late": 66}


# ---------------------------------------------------------------- reading
def normalise(frame):
    frame = frame.copy()
    frame[HIVE] = frame[HIVE].astype("string").str.strip()
    frame[TIME] = pd.to_datetime(frame[TIME])
    return frame


def read_forecasts(root):
    """All test forecasts: ten seeds for stochastic models, one fit for LR and EN."""
    columns = ["window", "model", "feature_block", "seed", HIVE, TIME, "y_true", "y_pred"]
    results = root / "06_Models" / "results"
    parts = [pd.read_csv(folder / "seed_predictions.csv", usecols=columns, low_memory=False)
             for folder in (results, results / "tft")]
    parts = [frame[~frame.model.isin(DETERMINISTIC)] for frame in parts]
    for window in WINDOWS:
        path = results / "tabular" / f"run_{window}" / "tabular_test_predictions_4h.csv"
        frame = pd.read_csv(path, usecols=["model", "feature_block", HIVE, TIME, "y_true", "y_pred"],
                            low_memory=False)
        parts.append(frame[frame.model.isin(DETERMINISTIC)].assign(window=window, seed=42))
    return normalise(pd.concat(parts, ignore_index=True))


def read_seasonal(root):
    parts = []
    for window in WINDOWS:
        path = root / "04_Model_Inputs" / window / "tabular_test.csv"
        frame = pd.read_csv(path, usecols=KEYS + [TARGET_COL, SEASONAL_COL], low_memory=False)
        parts.append(normalise(frame).assign(window=window))
    seasonal = pd.concat(parts, ignore_index=True)
    if seasonal.duplicated(["window"] + KEYS).any():
        raise RuntimeError("Duplicated hive-hour keys in the model inputs.")
    return seasonal


def validate(forecasts):
    """Every case complete, seeds as expected, all seeds on the same test rows."""
    for window in WINDOWS:
        common = None
        for model in MODELS:
            for block in BLOCKS:
                case = forecasts[(forecasts.window == window) & (forecasts.model == model)
                                 & (forecasts.feature_block == block)]
                seeds = {42} if model in DETERMINISTIC else SEEDS
                if case.empty or set(case.seed) != seeds:
                    raise RuntimeError(f"Missing forecasts or unexpected seeds: {window}/{model}/{block}.")
                if case.duplicated(["seed"] + KEYS).any():
                    raise RuntimeError(f"Duplicated forecasts: {window}/{model}/{block}.")
                if case[["y_true", "y_pred"]].isna().any().any():
                    raise RuntimeError(f"Missing values: {window}/{model}/{block}.")
                rows = set(map(tuple, case.loc[case.seed == min(seeds), KEYS].astype(str).to_numpy()))
                if any(set(map(tuple, case.loc[case.seed == s, KEYS].astype(str).to_numpy())) != rows
                       for s in seeds):
                    raise RuntimeError(f"Seeds cover different test rows: {window}/{model}/{block}.")
                if common is None:
                    common = rows
                elif rows != common:
                    raise RuntimeError(f"Test rows differ across models: {window}/{model}/{block}.")


# ---------------------------------------------------------------- metrics
def correct_sign(y_true, y_pred):
    """Share of nonzero realised changes whose sign the forecast matches."""
    keep = y_true != 0
    return float(np.mean(np.sign(y_pred[keep]) == np.sign(y_true[keep])))


def sign_table(forecasts, seasonal):
    rows = []
    for (window, model, block), case in forecasts.groupby(["window", "model", "feature_block"]):
        shares = case.groupby("seed").apply(
            lambda f: correct_sign(f.y_true.to_numpy(), f.y_pred.to_numpy()), include_groups=False)
        rows.append({"window": window, "model": model, "feature_block": block,
                     "sign_pct": 100 * shares.mean(), "sign_pct_sd": 100 * shares.std(ddof=1)})
    table = pd.DataFrame(rows)

    # Baselines on exactly the same test rows (taken from Linear Regression, H).
    extra = []
    for window in WINDOWS:
        rows_ = forecasts[(forecasts.window == window) & (forecasts.model == "LinearRegression")
                          & (forecasts.feature_block == "HIVE_CORE")][KEYS + ["y_true"]]
        aligned = rows_.merge(seasonal[seasonal.window == window], on=KEYS, how="left",
                              validate="one_to_one")
        if aligned[[TARGET_COL, SEASONAL_COL]].isna().any().any():
            raise RuntimeError(f"Seasonal naive missing for some test rows: {window}.")
        if not np.allclose(aligned.y_true, aligned[TARGET_COL], atol=1e-10, rtol=0):
            raise RuntimeError(f"Forecast and input targets differ: {window}.")
        y = aligned.y_true.to_numpy()
        naive = correct_sign(y, aligned[SEASONAL_COL].to_numpy())
        for block in BLOCKS:
            extra.append({"window": window, "model": "SeasonalNaive", "feature_block": block,
                          "sign_pct": 100 * naive, "sign_pct_sd": np.nan})
            extra.append({"window": window, "model": "PositiveShare", "feature_block": block,
                          "sign_pct": 100 * np.mean(y[y != 0] > 0), "sign_pct_sd": np.nan,
                          "n_origins": len(y), "n_zero_realised": int(np.sum(y == 0))})
    return pd.concat([table, pd.DataFrame(extra)], ignore_index=True)


def leader_sign_check(forecasts):
    """Recompute the text's 76/79/66 under each plausible definition."""
    rows = []
    for window, (model, block) in LEADERS.items():
        case = forecasts[(forecasts.window == window) & (forecasts.model == model)
                         & (forecasts.feature_block == block)]
        mean_fc = case.groupby(KEYS, as_index=False).agg(y_true=("y_true", "first"),
                                                         y_pred=("y_pred", "mean"))
        y, f = mean_fc.y_true.to_numpy(), mean_fc.y_pred.to_numpy()
        per_seed = case.groupby("seed").apply(
            lambda c: correct_sign(c.y_true.to_numpy(), c.y_pred.to_numpy()), include_groups=False)
        definitions = {
            "seed-mean forecast, zeros excluded": 100 * correct_sign(y, f),
            "seed-mean forecast, zeros counted (y=0 right only if forecast=0)":
                100 * np.mean(np.sign(f) == np.sign(y)),
            "seed-mean forecast, zero realised counted as positive":
                100 * np.mean((f > 0) == (y >= 0)),
            "per seed then averaged, zeros excluded": 100 * per_seed.mean(),
        }
        for name, value in definitions.items():
            rows.append({"window": window, "model": model, "feature_block": block,
                         "definition": name, "sign_pct": value,
                         "text_pct": TEXT_SIGN_PCT[window],
                         "matches_text": round(value) == TEXT_SIGN_PCT[window]})
    return pd.DataFrame(rows)


def combination_table(forecasts):
    rows = []
    for window in WINDOWS:
        for block in BLOCKS:
            parts = {}
            for model in PAIR:
                parts[model] = forecasts[(forecasts.window == window) & (forecasts.model == model)
                                         & (forecasts.feature_block == block)]
            merged = parts[PAIR[0]].merge(parts[PAIR[1]], on=["seed"] + KEYS,
                                          suffixes=("_a", "_b"), validate="one_to_one")
            if len(merged) != len(parts[PAIR[0]]) or len(merged) != len(parts[PAIR[1]]):
                raise RuntimeError(f"TE and XGBoost forecast different rows: {window}/{block}.")
            if not np.allclose(merged.y_true_a, merged.y_true_b, atol=1e-10, rtol=0):
                raise RuntimeError(f"Targets differ between TE and XGBoost: {window}/{block}.")
            merged["y_true"] = merged.y_true_a
            merged["comb"] = 0.5 * (merged.y_pred_a + merged.y_pred_b)
            for label, column in ((PAIR[0], "y_pred_a"), (PAIR[1], "y_pred_b"),
                                  ("TE+XGB", "comb")):
                err = merged.y_true - merged[column]
                by_seed = err.groupby(merged.seed)
                rmse = by_seed.apply(lambda e: np.sqrt(np.mean(e ** 2)))
                mae = by_seed.apply(lambda e: np.mean(np.abs(e)))
                sign = merged.groupby("seed").apply(
                    lambda f, c=column: correct_sign(f.y_true.to_numpy(), f[c].to_numpy()),
                    include_groups=False)
                rows.append({"window": window, "feature_block": block, "forecast": label,
                             "rmse": rmse.mean(), "rmse_sd": rmse.std(ddof=1),
                             "mae": mae.mean(), "sign_pct": 100 * sign.mean()})
    return pd.DataFrame(rows)


def validation_selection(root):
    """Best tabular and best sequential model by validation RMSE, if it was saved."""
    pattern = re.compile(r"^(val|valid|validation)[_ ]?rmse$", re.IGNORECASE)
    results = root / "06_Models" / "results"
    sources = [results / "seed_runs.csv", results / "tft" / "seed_runs.csv"] + [
        results / "tabular" / f"run_{w}" / "tabular_metrics_by_window_4h.csv" for w in WINDOWS]
    parts = []
    for path in sources:
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        column = next((c for c in frame.columns if pattern.match(c)), None)
        if column is None:
            continue
        if "window" not in frame.columns:
            frame["window"] = path.parent.name.replace("run_", "")
        parts.append(frame[["window", "model", "feature_block", column]]
                     .rename(columns={column: "val_rmse"}))
    if not parts:
        return None
    val = (pd.concat(parts, ignore_index=True)
           .groupby(["window", "model", "feature_block"], as_index=False).val_rmse.mean())
    rows = []
    for window in WINDOWS:
        for block in BLOCKS:
            part = val[(val.window == window) & (val.feature_block == block)]
            for family, members in (("tabular", TABULAR), ("sequential", SEQUENTIAL)):
                fam = part[part.model.isin(members)]
                if fam.empty:
                    continue
                best = fam.loc[fam.val_rmse.idxmin()]
                rows.append({"window": window, "feature_block": block, "family": family,
                             "selected_model": best.model, "val_rmse": best.val_rmse})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- LaTeX
def latex_sign(table):
    columns = [(w, b) for w in WINDOWS for b in BLOCKS]
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\begin{tabular}{@{}l" + "r" * len(columns) + "@{}}", r"\toprule",
             "& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{w.capitalize()}}}" for w in WINDOWS) + r" \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             "Model & " + " & ".join(rf"$\mathit{{{BLOCKS[b]}}}$" for _, b in columns) + r" \\",
             r"\midrule"]
    models = table[table.model.isin(MODELS)]
    best = models.loc[models.groupby(["window", "feature_block"]).sign_pct.idxmax(),
                      ["window", "feature_block", "model"]]
    best = {(r.window, r.feature_block): r.model for r in best.itertuples()}
    index = table.set_index(["window", "model", "feature_block"]).sign_pct
    for model, label in list(MODELS.items()) + [("SeasonalNaive", "Seasonal naive")]:
        cells = []
        for w, b in columns:
            text = f"{index[(w, model, b)]:.1f}"
            cells.append(rf"\textbf{{{text}}}" if best.get((w, b)) == model else text)
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append("Positive realised change & " + " & ".join(
        f"{index[(w, 'PositiveShare', b)]:.1f}" for w, b in columns) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\label{tab:sign_accuracy}", r"\end{table}"]
    return "\n".join(lines)


def latex_combination(table):
    columns = [(w, b) for w in WINDOWS for b in BLOCKS]
    labels = {PAIR[0]: "Transformer Encoder", PAIR[1]: "XGBoost", "TE+XGB": "TE + XGBoost (equal weights)"}
    index = table.set_index(["window", "feature_block", "forecast"])
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\begin{tabular}{@{}l" + "r" * len(columns) + "@{}}", r"\toprule",
             "& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{w.capitalize()}}}" for w in WINDOWS) + r" \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             "& " + " & ".join(rf"$\mathit{{{BLOCKS[b]}}}$" for _, b in columns) + r" \\"]
    for metric, name in (("rmse", "RMSE"), ("mae", "MAE")):
        lines += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{name}}}}} \\"]
        for key, label in labels.items():
            lines.append(rf"\quad {label} & " + " & ".join(
                f"{index.loc[(w, b, key), metric]:.4f}" for w, b in columns) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\label{tab:combination}", r"\end{table}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "07_Statistical_Tests" / "sign_accuracy_and_combination"

    forecasts = read_forecasts(root)
    validate(forecasts)
    seasonal = read_seasonal(root)

    signs = sign_table(forecasts, seasonal)
    check = leader_sign_check(forecasts)
    combination = combination_table(forecasts)
    selection = validation_selection(root)

    output.mkdir(parents=True, exist_ok=True)
    signs.to_csv(output / "sign_accuracy.csv", index=False)
    check.to_csv(output / "leader_sign_check.csv", index=False)
    combination.to_csv(output / "combination_te_xgboost.csv", index=False)
    (output / "sign_accuracy.tex").write_text(latex_sign(signs), encoding="utf-8")
    (output / "combination_te_xgboost.tex").write_text(latex_combination(combination), encoding="utf-8")
    if selection is not None:
        selection.to_csv(output / "validation_selection.csv", index=False)

    pd.set_option("display.width", 160)
    print("Sign accuracy (percent of nonzero realised changes, seed average):")
    wide = signs.pivot_table(index="model", columns=["window", "feature_block"], values="sign_pct")
    print(wide.reindex(list(MODELS) + ["SeasonalNaive", "PositiveShare"])
              .reindex(columns=[(w, b) for w in WINDOWS for b in BLOCKS]).round(1).to_string())
    print("\nWindow leaders against the text (76, 79, 66 percent):")
    print(check[["window", "model", "feature_block", "definition", "sign_pct", "matches_text"]]
          .round(1).to_string(index=False))
    print("\nTE + XGBoost combination (seed averages):")
    print(combination.round(4).to_string(index=False))
    if selection is None:
        print("\nNo validation RMSE found in the saved results: the TE + XGBoost pair cannot be "
              "justified from validation with these files.")
    else:
        print("\nBest model by validation RMSE in each family:")
        print(selection.round(4).to_string(index=False))
    print(f"\nSaved outputs in: {output}")


if __name__ == "__main__":
    main()
