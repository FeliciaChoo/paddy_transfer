"""
build_causal70_features.py -- a strictly causal Day-70 variant of the stage table, for a SENSITIVITY check. It never overwrites transfer_stage_dataset.csv.

    python pipeline/build_causal70_features.py --clean eda/DailyGranary_clean.csv --stage data/transfer_stage_dataset.csv --out data

What is causal here (every value of a granary-year uses only decades up to green-up + 7, i.e. Day 70):
  * smoothing     a TRAILING Savitzky-Golay filter (window 5, order 2, fitted on decades k-4..k, evaluated at k): no decade after k is used. Leading gaps are not
                  back-filled from the future; gaps are filled forward only.
  * green-up      the first decade k at which the causal smoothed EVI is at least  DELTA  above its running minimum and rising. DELTA = 0.20 x the median
                  full-season amplitude of the existing table: ONE dataset-level constant (like a hyperparameter), NOT a per-row peak anchor.
  * windows       vegetative = decades g..g+3, reproductive = g+4..g+6 (the same windows as the main table); ripening, Cycle 2, peak and green-up timing are left missing.
  * Optical_Valid_Fraction  the mean of Optical_Observed over decades g..g+6 only (the main table uses the whole year).
Caveat: DELTA is calibrated once on all 81 granary-years' amplitudes. It is a single scalar, but it is not itself fitted out-of-sample.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_stage_features as B   # noqa: E402


def ffill_only(v):
    return pd.Series(v, dtype=float).ffill().values


def trailing_sg(x, window=5, order=2):
    s = np.full(len(x), np.nan)
    for k in range(len(x)):
        lo = max(0, k - window + 1)
        seg = x[lo:k + 1]
        ok = ~np.isnan(seg)
        if ok.sum() == 0:
            continue
        if ok.sum() <= order:
            s[k] = seg[ok][-1]
            continue
        t = np.arange(lo, k + 1)[ok]
        s[k] = np.polyval(np.polyfit(t - k, seg[ok], order), 0.0)
    return s


def causal_greenup(s, delta):
    run_min, prev = np.inf, np.nan
    for k, v in enumerate(s):
        if np.isnan(v):
            continue
        run_min = min(run_min, v)
        if v - run_min >= delta and (np.isnan(prev) or v > prev):
            return k
        prev = v
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--clean", default="eda/DailyGranary_clean.csv")
    ap.add_argument("--stage", default="data/transfer_stage_dataset.csv")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    Y = pd.read_csv(a.stage)
    need = ["District", "Year", "Decade_N", "Pixel_ID", "Optical_Observed"] + list(B.DRV)
    c = pd.read_csv(a.clean, usecols=need)
    dec_all = c.groupby(["District", "Year", "Decade_N"]).agg(**{v: (k, "mean") for k, v in B.DRV.items()}, Optical_Observed=("Optical_Observed", "mean")).reset_index()
    amps = []
    for _, d in dec_all.groupby(["District", "Year"]):
        d = d.sort_values("Decade_N")
        if len(d) == 36:
            x = B.interp(d["EVI"].values)
            if not np.isnan(x).any():
                s = savgol_filter(x, B.SG_WINDOW, B.SG_ORDER)
                amps.append(s.max() - s.min())
    delta = B.RISE * float(np.median(amps))
    print(f"DELTA = {B.RISE} x median amplitude {np.median(amps):.3f} = {delta:.4f}")
    S = Y.copy()
    for col in S.columns:                                    # everything beyond Day 70, or from Cycle 2, is removed
        if col.endswith(("_rip", "Peak_Decade")) or col.startswith("C2_"):
            S[col] = np.nan
    stage_cols = [x for x in S.columns if x.startswith("C1_") and x.endswith(("_veg", "_rep"))]
    S[stage_cols] = np.nan
    diag = []
    for (g, yr), d in dec_all.groupby(["District", "Year"]):
        d = d.sort_values("Decade_N").reset_index(drop=True)
        if len(d) != 36:
            continue
        i = S.index[(S.District == g) & (S.Year == yr)]
        if len(i) != 1:
            continue
        i = i[0]
        s = trailing_sg(ffill_only(d["EVI"].values))
        k = causal_greenup(s, delta)
        orig = Y.loc[i, "C1_Greenup_Decade"]
        diag.append(dict(District=g, Year=int(yr), greenup_main_table=orig, greenup_causal=np.nan if k is None else k + 1))
        if k is None:
            S.loc[i, "C1_Greenup_Decade"] = np.nan
            S.loc[i, "Optical_Valid_Fraction"] = np.nan
            continue
        S.loc[i, "C1_Greenup_Decade"] = k + 1
        for st, (lo_, hi_) in list(B.STAGES.items())[:2]:    # veg, rep only
            for v in B.STAGE_VARS[st]:
                lo, hi = k + lo_, min(k + hi_, 36)
                if k + lo_ >= 36 or (v != "EVI" and v not in d.columns):
                    continue
                seg = s[lo:hi] if v == "EVI" else d[v].values[lo:hi]
                seg = seg[~np.isnan(seg)]
                if len(seg) >= max(1, (hi_ - lo_) // 2):
                    S.loc[i, f"C1_{v}_{st}"] = float(seg.sum() if v == "Rain_mm" else seg.mean())
        w = d["Optical_Observed"].values[k:min(k + 7, 36)]
        S.loc[i, "Optical_Valid_Fraction"] = float(np.nanmean(w)) if len(w) else np.nan
    os.makedirs(a.out, exist_ok=True)
    S.round(4).to_csv(os.path.join(a.out, "transfer_stage_dataset_causal70.csv"), index=False)
    D = pd.DataFrame(diag)
    D["shift_decades"] = D.greenup_causal - D.greenup_main_table
    D.to_csv(os.path.join(a.out, "causal70_greenup_diagnostics.csv"), index=False)
    print(f"wrote transfer_stage_dataset_causal70.csv ({len(S)} rows); causal green-up found in {int(D.greenup_causal.notna().sum())}/{len(D)} granary-years")
    print("green-up shift vs main table (decades): " + D.shift_decades.describe().round(2).to_dict().__repr__())
    print("rows with a missing stage feature, main vs causal:", int(Y[stage_cols].isna().any(axis=1).sum()), "vs", int(S[stage_cols].isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()
