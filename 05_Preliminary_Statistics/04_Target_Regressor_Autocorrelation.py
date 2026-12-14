"""Within-hive lag correlations of the target and the tabular regressors (appendix table).

For each test window (early, mid, late), each variable v and each lag l in hours,
the script pairs v(i, t) with v(i, t - l) of the same hive i, removes each hive's
mean from both sides, and computes one pooled Pearson correlation. Hours are never
filled and pairs never cross a missing hour.

Run this file after input construction; no model estimation is needed. Output:
05_Preliminary_Statistics/outputs/target_regressor_autocorrelation.
Optional arguments: --root PATH --output-dir PATH.

Reading order: run() is the whole procedure; below it are the data checks, the
correlation itself, and the output files. The long LaTeX and README texts are
at the end.
"""


import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# Settings
# ============================================================
HIVE = "hive_id"
TIME = "ts_hour"
KEYS = [HIVE, TIME]
LAGS = (1, 2, 3, 4, 24, 48)
TABLE_LAGS = (1, 4, 24)
WINDOW_NAMES = ("early", "mid", "late")


# ============================================================
# Main procedure
# ============================================================
def run(root, output_dir):
    """Compute the lag correlations for the three test windows and save all outputs."""
    sys.path.insert(0, str(root / "06_Models"))
    import model_config as cfg
    import model_data

    if Path(cfg.ROOT).resolve() != root.resolve():
        raise RuntimeError("A different project's model_config is loaded; use a fresh console.")
    if (cfg.HIVE_COL, cfg.TIME_COL, cfg.HORIZON_HOURS) != (HIVE, TIME, 4):
        raise RuntimeError("The hive, timestamp or four-hour target contract changed.")
    hive, all_features, panels, labels = feature_panels(cfg, model_data)
    target = cfg.TARGET_COL
    variables = [v for _, names in panels for v in names]
    hourly_path = root / "01_Preliminaries" / "hourly_dataframe_new.csv"
    hourly = read_hourly_changes(hourly_path)
    sources = [hourly_path, model_data.TABULAR_FEATURE_FILE,
               Path(cfg.__file__), Path(model_data.__file__)]

    rows, audits, pair_audits = [], [], []
    for window_id, name, bounds in cfg.select_windows("all")[0]:
        frame = checked_test_sample(model_data, window_id, name, bounds, hive, all_features, target)
        max_error = verify_target(frame, hourly, target, cfg.HORIZON_HOURS)
        audits.append({
            "window": name, "test_start": str(bounds[2].date()),
            "test_end": str(bounds[3].date()), "n_observations": len(frame),
            "n_hives": frame[HIVE].nunique(), "n_date_hour_groups": frame[TIME].nunique(),
            "h_hw_samples_identical": True, "target_max_abs_reconstruction_error": max_error,
        })
        window_rows, window_pairs = window_correlations(frame, name, variables, labels)
        rows += window_rows
        pair_audits += window_pairs
        sources += [root / "04_Model_Inputs" / name / "tabular_test.csv",
                    root / "04_Model_Inputs" / name / "tabular_regime_thresholds.csv"]
        print(f"{name.title()}: {len(frame):,} observations, {frame[HIVE].nunique()} hives; "
              f"98 origins; H/HW and reconstructed target verified.")

    results = pd.DataFrame(rows)
    if len(results) != 26 * 3 * len(LAGS):
        raise RuntimeError("Incomplete diagnostic output.")
    save_outputs(output_dir, results, audits, pair_audits, variables, panels, labels, sources)
    print("\nTarget lag correlations:")
    print(results.loc[results.variable.eq(target), ["window", "lag_hours", "correlation", "n_pairs"]].to_string(index=False))
    print(f"\nSaved appendix table and diagnostic files in: {output_dir}")
    return results


def main():
    """Parse --root and --output-dir, then run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output_dir = args.output_dir or root / "05_Preliminary_Statistics" / "outputs" / "target_regressor_autocorrelation"
    run(root, output_dir)


# ============================================================
# Reading and checking the saved test data
# ============================================================
def feature_panels(cfg, model_data):
    """Return the hive and full feature lists, the three table panels and their labels."""
    definitions = model_data.tabular_features()
    hive = definitions["blocks"]["HIVE_CORE"]
    weather = definitions["weather"] + definitions["weather_regimes"]
    all_features = definitions["blocks"]["HIVE_PLUS_WEATHER"]
    if len(hive) != 17 or len(all_features) != 25 or set(all_features) != set(LABELS):
        raise RuntimeError("The tabular feature contract changed; review the table labels.")
    target = cfg.TARGET_COL
    panels = [("Panel A: Forecasting target", [target]),
              ("Panel B: Hive regressors (H and H+W)", hive),
              ("Panel C: Weather regressors (H+W)", weather)]
    labels = {**LABELS, target: r"$y^{(4)}_{i,t}$"}
    return hive, all_features, panels, labels


def read_hourly_changes(hourly_path):
    """Hourly weight changes of the cleaned panel, used to rebuild the target."""
    hourly = pd.read_csv(hourly_path, usecols=KEYS + ["delta_w"], dtype={HIVE: "string"})
    hourly[TIME] = pd.to_datetime(hourly[TIME], errors="raise")
    hourly[HIVE] = hourly[HIVE].str.strip()
    return hourly


def validate_keys(frame):
    """Require one observation per hive and exact hourly timestamp."""
    if frame[KEYS].isna().any().any():
        raise ValueError("Missing hive identifiers or timestamps.")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate hive-hour observations.")
    if not frame[TIME].eq(frame[TIME].dt.floor("h")).all():
        raise ValueError("Timestamps must fall on exact hours.")


def checked_test_sample(model_data, window_id, name, bounds, hive, all_features, target):
    """Load one saved test window and check that the H and H+W samples are identical."""
    _, _, frame = model_data.load_tabular_periods(window_id, name, bounds)
    validate_keys(frame)
    if not frame["hour"].eq(frame[TIME].dt.hour).all():
        raise RuntimeError(f"{name}: hour field differs from timestamp.")
    if not pd.to_datetime(frame["date"]).eq(frame[TIME].dt.normalize()).all():
        raise RuntimeError(f"{name}: date field differs from timestamp.")
    H, _, _ = model_data.prepare_tabular(frame, hive)
    HW, _, _ = model_data.prepare_tabular(frame, all_features)
    common = KEYS + ["date", "hour", target] + hive
    pd.testing.assert_frame_equal(
        H[list(dict.fromkeys(common))].sort_values(KEYS).reset_index(drop=True),
        HW[list(dict.fromkeys(common))].sort_values(KEYS).reset_index(drop=True),
        check_exact=True,
    )
    if len(HW) != len(frame):
        raise RuntimeError(f"{name}: non-finite input values would remove saved test rows.")
    frame = HW.sort_values(KEYS).reset_index(drop=True)
    n_origins = frame[TIME].nunique()
    if n_origins != 98:
        raise RuntimeError(f"{name}: expected 98 test date-hour groups, found {n_origins}.")
    return frame


def verify_target(frame, hourly, target, horizon):
    """Reconstruct the target from four exact future hourly differences."""
    validate_keys(hourly)
    changes = hourly.set_index(KEYS)["delta_w"]
    future = []
    for step in range(1, horizon + 1):
        keys = pd.MultiIndex.from_arrays(
            [frame[HIVE], frame[TIME] + pd.Timedelta(hours=step)], names=KEYS
        )
        future.append(changes.reindex(keys).to_numpy(dtype=float))
    future = np.column_stack(future)
    if not np.isfinite(future).all():
        raise RuntimeError("Saved target includes missing/invalid future differences.")
    reconstructed = future.sum(axis=1)
    saved = frame[target].to_numpy(dtype=float)
    if not np.allclose(saved, reconstructed, atol=1e-10, rtol=0):
        raise RuntimeError("Saved target does not match the sum of four future differences.")
    return float(np.max(np.abs(saved - reconstructed)))


# ============================================================
# The lag correlation
# ============================================================
def lag_pairs(frame, variables, lag):
    """Match t with t-lag within a hive, never across a missing-hour gap."""
    if not isinstance(lag, (int, np.integer)) or lag <= 0:
        raise ValueError("Lag must be a positive integer number of hours.")
    validate_keys(frame)
    current = frame[KEYS + list(variables)].copy()
    previous = current.rename(columns={v: f"{v}__lag" for v in variables})
    previous[TIME] = previous[TIME] + pd.Timedelta(hours=int(lag))
    return current.merge(previous, on=KEYS, how="inner", validate="one_to_one")


def within_hive_correlation(pairs, variable):
    """Pool paired values after separately centering both sides within hive.

    Means use only the matched pairs for this variable and lag. This is a
    paired Pearson coefficient, not a gamma(lag)/gamma(0) regular-grid ACF
    and not an equal-weight average of separate hive correlations.
    """
    data = pairs[[HIVE, variable, f"{variable}__lag"]].rename(
        columns={variable: "current", f"{variable}__lag": "lagged"}
    )
    finite = np.isfinite(data[["current", "lagged"]].to_numpy(dtype=float)).all(axis=1)
    data = data.loc[finite].copy()
    result = {
        "correlation": np.nan,
        "n_pairs": len(data),
        "n_hives": data[HIVE].nunique(),
        "n_hives_varying_both": 0,
        "status": "no_pairs",
    }
    if data.empty:
        return result

    # 1. Subtract each hive's mean, separately for v(t) and v(t - lag).
    values = data[["current", "lagged"]]
    groups = data.groupby(HIVE, sort=False)[["current", "lagged"]]
    centered = values - groups.transform("mean")
    spans = groups.transform("max") - groups.transform("min")
    scale = groups.transform("max").abs().combine(groups.transform("min").abs(), np.maximum)
    # 2. A hive whose value never changes (e.g. its coordinates) must center to
    #    exactly zero; remove the tiny rounding residue of the subtraction.
    constant = spans <= 64 * np.finfo(float).eps * scale.clip(lower=1.0)
    centered = centered.mask(constant, 0.0)
    varying_both = (~constant).all(axis=1)
    result["n_hives_varying_both"] = data.loc[varying_both, HIVE].nunique()
    # 3. Pooled Pearson correlation of the centered pairs over all hives.
    x, y = centered.to_numpy(dtype=float).T
    xx, yy = float(x @ x), float(y @ y)
    if xx == 0 or yy == 0:
        result["status"] = "no_within_hive_variation"
        return result
    rho = float((x @ y) / np.sqrt(xx * yy))
    if abs(rho) > 1 + 1e-12:
        raise RuntimeError("Computed correlation outside [-1, 1].")
    result.update(correlation=float(np.clip(rho, -1, 1)), status="ok")
    return result


def window_correlations(frame, name, variables, labels):
    """Lag correlations of every variable at every lag; also the pair counts per lag."""
    rows, pair_audits = [], []
    for lag in LAGS:
        pairs = lag_pairs(frame, variables, lag)
        pair_audits.append({"window": name, "lag_hours": lag,
                            "n_pairs": len(pairs), "n_hives": pairs[HIVE].nunique()})
        for variable in variables:
            rows.append({"window": name, "variable": variable,
                         "label_latex": labels[variable], "lag_hours": lag,
                         **within_hive_correlation(pairs, variable)})
    return rows, pair_audits


# ============================================================
# Output files
# ============================================================
def save_outputs(output_dir, results, audits, pair_audits, variables, panels, labels, sources):
    """Write the CSV results, the LaTeX table, the provenance hashes and a README."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "autocorrelation_all_lags.csv", index=False)
    pd.DataFrame(audits).to_csv(output_dir / "sample_audit.csv", index=False)
    pd.DataFrame(pair_audits).to_csv(output_dir / "lag_pair_counts.csv", index=False)
    wide = results.pivot(index="variable", columns=["window", "lag_hours"], values="correlation")
    wide = wide.reindex(index=variables, columns=pd.MultiIndex.from_product([WINDOW_NAMES, TABLE_LAGS]))
    wide.columns = [f"{window}_{lag}h" for window, lag in wide.columns]
    wide.to_csv(output_dir / "table_target_regressor_autocorrelation.csv")
    table = make_table(results, panels, labels)
    for suffix in (".tex", ".txt"):
        (output_dir / f"table_target_regressor_autocorrelation{suffix}").write_text(table, encoding="utf-8")
    (output_dir / "appendix_target_regressor_autocorrelation.tex").write_text(METHODS + table, encoding="utf-8")
    provenance = {
        "scope": "Three test windows; saved common complete-case tabular inputs",
        "statistic": "Pooled matched-pair Pearson correlation after separate within-hive centering",
        "lags_hours": list(LAGS), "displayed_lags_hours": list(TABLE_LAGS),
        "n_series": len(variables), "n_results": len(results),
        "source_sha256": {str(path): sha256(path) for path in sources},
        "script_sha256": sha256(Path(__file__)),
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    (output_dir / "README.txt").write_text(README_TEXT, encoding="utf-8")


def make_table(results, panels, labels):
    """LaTeX table of the correlations at 1, 4 and 24 hours for the three windows."""
    lookup = results.set_index(["window", "variable", "lag_hours"])["correlation"]
    lines = [
        r"\begin{table}[p]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{9}{r}@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{\textbf{Early}} & \multicolumn{3}{c}{\textbf{Mid}} & \multicolumn{3}{c}{\textbf{Late}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        r"\textbf{Variable} & 1 h & 4 h & 24 h & 1 h & 4 h & 24 h & 1 h & 4 h & 24 h \\",
    ]
    for title, variables in panels:
        lines += [r"\midrule", rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for variable in variables:
            cells = [number(lookup.loc[(w, variable, lag)]) for w in WINDOW_NAMES for lag in TABLE_LAGS]
            lines.append(labels[variable] + " & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular*}",
        r"\label{tab:target_regressor_autocorrelation}",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"\emph{Notes.} Only exact timestamp pairs from the same hive and test window are used. Both dates must be available forecast origins (09:00--15:00). Each paired variable is centered separately within hive before pooling; these are not correlations of hive-averaged series. Hive regressors are shared by H and H+W, while weather regressors enter H+W only. Time controls are deterministic. Coordinates contribute only their within-hive changes. A dash denotes undefined correlation due to zero within-hive variation or no valid pairs. No significance tests are performed.",
        r"\end{minipage}", r"\end{table}", "",
    ]
    return "\n".join(lines)


def number(value):
    """Format a correlation with three decimals; missing values become ---."""
    if not np.isfinite(value):
        return "---"
    return f"{0.0 if abs(value) < 0.0005 else value:.3f}"


def sha256(path):
    """SHA-256 of a file, read in 1 MB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ============================================================
# Texts written to the output files
# LABELS: LaTeX symbol of each variable. METHODS: appendix paragraph placed
# before the table. README_TEXT: notes saved next to the results.
# ============================================================
LABELS = {
    "delta_w": r"$\Delta w_{i,t}$",
    "delta_w_l1": r"$\Delta w_{i,t-1}$",
    "delta_w_l2": r"$\Delta w_{i,t-2}$",
    "delta_w_l3": r"$\Delta w_{i,t-3}$",
    "delta_w_l24": r"$\Delta w_{i,t-24}$",
    "target_same_hour_l1d": r"$y^{(4)}_{i,t-24}$",
    "recent_abs_delta_sum_4h": r"$A^{4h}_{i,t}$",
    "day_delta_sum_since_7": r"$W^{\mathrm{day}}_{i,t}$",
    "day_abs_delta_sum_since_7": r"$A^{\mathrm{day}}_{i,t}$",
    "hour_sin": r"$\sin\theta_t$",
    "hour_cos": r"$\cos\theta_t$",
    "latitude": r"$\mathrm{lat}_{i,t}$",
    "longitude": r"$\mathrm{lon}_{i,t}$",
    "rolling_high_recent_activity_regime": r"$\mathbb{I}^{\mathrm{hi}}_{i,t}$",
    "rolling_low_recent_activity_regime": r"$\mathbb{I}^{\mathrm{lo}}_{i,t}$",
    "recent_net_gain_regime": r"$\mathbb{I}^{\mathrm{gain}}_{i,t}$",
    "recent_net_loss_regime": r"$\mathbb{I}^{\mathrm{loss}}_{i,t}$",
    "temp_c_mean_4h": r"$\overline{T}^{4h}_{i,t}$",
    "rain_mm_sum_4h": r"$R^{4h}_{i,t}$",
    "solar_wm2_sum_4h": r"$S^{4h}_{i,t}$",
    "dewpoint_c_mean_4h": r"$\overline{D}^{4h}_{i,t}$",
    "pressure_change_4h": r"$\Delta P^{4h}_{i,t}$",
    "weather_dry_regime": r"$\mathbb{I}^{\mathrm{dry}}_{i,t}$",
    "weather_solar_good_range_regime": r"$\mathbb{I}^{\mathrm{sol}}_{i,t}$",
    "weather_temp_good_range_regime": r"$\mathbb{I}^{\mathrm{tmp}}_{i,t}$",
}

METHODS = r"""\subsection{Autocorrelation diagnostics}
\label{app:target_regressor_autocorrelation}
We examine serial dependence in the constructed target and all 25 tabular
regressors on the same test observations used by the forecasting models.
The analysis is performed separately for the Early, Mid, and Late windows.
Regressors and their training-calibrated indicator thresholds are used as saved;
no thresholds, transformations or models are re-estimated.
For variable $v$ and lag $\ell$ (measured in elapsed hours), let
$\mathcal{P}_{i,w,\ell}$ contain the forecast origins $t$ for which both
$(i,t)$ and $(i,t-\ell)$ are observed in test window $w$.
Let $\bar v^{+}_{i,w,\ell}$ and $\bar v^{-}_{i,w,\ell}$ denote the means of
$v_{i,t}$ and $v_{i,t-\ell}$ over these matched pairs, respectively.
We calculate the pooled within-hive lag correlation as
\begin{equation}
\widehat\rho_{w,v}(\ell)=
\frac{
\sum_i\sum_{t\in\mathcal{P}_{i,w,\ell}}
(v_{i,t}-\bar v^{+}_{i,w,\ell})
(v_{i,t-\ell}-\bar v^{-}_{i,w,\ell})
}{
\sqrt{
\left[\sum_i\sum_{t\in\mathcal{P}_{i,w,\ell}}
(v_{i,t}-\bar v^{+}_{i,w,\ell})^2\right]
\left[\sum_i\sum_{t\in\mathcal{P}_{i,w,\ell}}
(v_{i,t-\ell}-\bar v^{-}_{i,w,\ell})^2\right]
}}.
\end{equation}
This is a descriptive paired Pearson correlation after removing hive-specific
levels, not an equal-weight average of separate hive coefficients. It differs
from the usual autocovariance-ratio ACF for a complete regularly sampled series.
No missing hours are filled, no hives are joined, and the overnight gap is not
treated as a one-hour lag. The table reports lags 1, 4, and 24 hours; results at
2, 3, and 48 hours and pair counts are also saved by the diagnostic script.
The target's overlapping four-hour construction can itself produce short-lag
dependence. Correlations of clock controls reflect their deterministic design.
These diagnostics concern inputs and the target, not forecast-error or loss
differentials, and do not by themselves justify a particular HAC bandwidth.
They are descriptive; no independent-observation significance tests are applied.

"""

README_TEXT = (
    "Read-only diagnostic; no estimation, seeds, permutation or pipeline changes.\n"
    "table_target_regressor_autocorrelation.tex/.txt: compact appendix table.\n"
    "appendix_target_regressor_autocorrelation.tex: methods plus table.\n"
    "LaTeX packages: amsmath, amssymb, booktabs. No special custom column types.\n"
    "autocorrelation_all_lags.csv: all 468 coefficients and per-variable counts.\n"
    "sample_audit.csv: observations, hives, origins and target checks.\n"
    "lag_pair_counts.csv: exact matched-pair counts at each lag.\n"
    "provenance.json: hashes of input files and diagnostic script.\n"
    "Lags are elapsed hours, not row offsets among 7 daily origins.\n"
    "Demeaning removes between-hive levels, not time-of-day effects or trends.\n"
    "Do not interpret these as stationarity tests or HAC-bandwidth validation.\n"
    "Clock correlations are mechanical. Location results concern within-hive changes only.\n"
    "Overview of autocorrelation: https://otexts.com/fpp3/acf.html\n"
)


if __name__ == "__main__":
    main()
