"""How much target history does a method need? Error against the number of prior target seasons, from the FORWARD folds that are already in the benchmark files.

Replaces the '10 / 25 / 50 / 100% of the target data' test, which is not meaningful with 7-9 seasons per granary (10% is less than one season).

LIMITATION (read before using it): in forward validation the number of prior seasons and the TEST YEAR are the same thing (2 prior seasons = test year 2019, ..., 8 = 2025), so this
curve mixes 'more history' with 'a different calendar year' (cloud cover, weather, the yield decline). It is descriptive, not a clean test of history length. A clean test keeps the
test years fixed (for example 2023-2025) and truncates the training window to the last k seasons with Config.max_target_train_groups = k (k = 2 ... 6); that needs new runs.
Forward validation needs at least two prior seasons, so the curve runs from 2 prior seasons (test year 2019) to 8 (test year 2025). Each point pools only the 8-9 granaries
that have a test year with that history, so it is noisy: read the trend, not single points.

    python pipeline/history_curve.py --pairs data/benchmark_donor_logo_pairs.csv --out data/history_curve.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

BASELINES = {"target_only": "err_target_only", "persistence": "err_persistence", "season_trend": "err_season_trend", "target_mean": "err_target_mean", "source_only": "err_source_only"}


def history_curve(pairs: pd.DataFrame, first_year: int = None) -> pd.DataFrame:
    """-> long table: n_prior_seasons, series ('method' or 'baseline: ...'), n, MAE (kg/ha), mean difference to Target-Only and to Persistence (negative = better than it)"""
    f = pairs[pairs.strategy == "forward"].copy()
    y0 = int(f.group.min() - 2) if first_year is None else first_year                   # forward needs two prior seasons, so the first test year is the first year + 2
    f["n_prior"] = f.group - y0
    rows = []
    for (n, m), d in f.groupby(["n_prior", "method"]):
        r = dict(n_prior_seasons=int(n), test_year=int(d.group.iloc[0]), series=m, n=len(d), MAE_kg_ha=float(d.err_transfer.mean()))
        for tag, col in (("mean_diff_vs_target_only", "err_target_only"), ("mean_diff_vs_persistence", "err_persistence")):
            r[tag] = float((d.err_transfer - d[col]).mean()) if col in d.columns else np.nan
        rows.append(r)
    ref = f[f.method == f.method.iloc[0]]                                                 # the baselines do not depend on the method: take them once
    for n, d in ref.groupby("n_prior"):
        for b, col in BASELINES.items():
            if col in d.columns and d[col].notna().any():
                rows.append(dict(n_prior_seasons=int(n), test_year=int(d.group.iloc[0]), series=f"baseline: {b}", n=int(d[col].notna().sum()), MAE_kg_ha=float(d[col].mean()), mean_diff_vs_target_only=np.nan, mean_diff_vs_persistence=np.nan))
    return pd.DataFrame(rows).sort_values(["series", "n_prior_seasons"]).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pairs", default="data/benchmark_donor_logo_pairs.csv")
    ap.add_argument("--out", default="data/history_curve.csv")
    a = ap.parse_args()
    t = history_curve(pd.read_csv(a.pairs))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t.round(1).to_csv(a.out, index=False)
    show = t[t.series.isin(["detrended_residual_transfer", "delta_two_stage_tradaboost_r2", "baseline: persistence", "baseline: target_only"])]
    print("NOTE: each row is also a different test year (test_year = 2017 + n_prior_seasons): history length and calendar year are confounded.")
    print(show.pivot(index=["n_prior_seasons", "test_year"], columns="series", values="MAE_kg_ha").round(0).to_string())
