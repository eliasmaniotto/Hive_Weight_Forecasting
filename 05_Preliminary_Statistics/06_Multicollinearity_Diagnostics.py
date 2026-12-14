"""Check multicollinearity in every final tabular training design."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE.parent / "06_Models"
sys.path.insert(0, str(MODELS_DIR))

import model_config as cfg
import model_data as data


OUT_DIR = HERE / "multicollinearity_diagnostics"
BLOCKS = ("HIVE_CORE", "HIVE_PLUS_WEATHER")


def variance_inflation_factors(X):
    scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
    rows = []
    for feature in scaled:
        target = scaled[feature]
        regressors = scaled.drop(columns=feature)
        r2 = LinearRegression().fit(regressors, target).score(regressors, target)
        rows.append((feature, np.inf if r2 >= 1 else 1 / (1 - r2)))
    return pd.DataFrame(rows, columns=["feature", "vif"])


def correlation_pairs(X):
    correlation = X.corr().abs()
    upper = correlation.where(
        np.triu(np.ones(correlation.shape), k=1).astype(bool)
    )
    return (
        upper.stack()
        .rename("absolute_correlation")
        .reset_index()
        .rename(columns={"level_0": "feature_1", "level_1": "feature_2"})
        .sort_values("absolute_correlation", ascending=False)
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    definitions = data.tabular_features()
    summaries = []
    all_vifs = []
    high_pairs = []
    constants = []

    for window_id, window_name, window in cfg.select_windows("all")[0]:
        train, _, _ = data.load_tabular_periods(window_id, window_name, window)
        for block in BLOCKS:
            features = definitions["blocks"][block]
            _, X, _ = data.prepare_tabular(train, features)
            constant = X.columns[X.nunique(dropna=False).le(1)].tolist()
            for feature in constant:
                constants.append({
                    "window": window_name,
                    "feature_block": block,
                    "feature": feature,
                })

            usable = X.drop(columns=constant)
            scaled = StandardScaler().fit_transform(usable)
            rank = int(np.linalg.matrix_rank(scaled))
            condition_number = float(np.linalg.cond(scaled))
            vifs = variance_inflation_factors(usable)
            pairs = correlation_pairs(usable)

            vifs.insert(0, "feature_block", block)
            vifs.insert(0, "window", window_name)
            all_vifs.append(vifs)

            flagged = pairs[pairs["absolute_correlation"].ge(0.90)].copy()
            flagged.insert(0, "feature_block", block)
            flagged.insert(0, "window", window_name)
            high_pairs.append(flagged)

            summaries.append({
                "window": window_name,
                "feature_block": block,
                "n_obs": len(X),
                "n_features": X.shape[1],
                "rank": rank,
                "condition_number": condition_number,
                "max_absolute_correlation": float(
                    pairs["absolute_correlation"].max()
                ),
                "max_vif": float(vifs["vif"].max()),
                "n_constant_features": len(constant),
            })

    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT_DIR / "multicollinearity_summary.csv", index=False)
    pd.concat(all_vifs, ignore_index=True).to_csv(
        OUT_DIR / "variance_inflation_factors.csv", index=False
    )
    pd.concat(high_pairs, ignore_index=True).to_csv(
        OUT_DIR / "high_correlation_pairs.csv", index=False
    )
    pd.DataFrame(
        constants, columns=["window", "feature_block", "feature"]
    ).to_csv(OUT_DIR / "constant_features.csv", index=False)

    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nSaved diagnostics in: {OUT_DIR}")


if __name__ == "__main__":
    main()
