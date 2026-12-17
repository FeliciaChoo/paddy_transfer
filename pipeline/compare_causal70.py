"""
compare_causal70.py -- (1) sensitivity of the benchmark to a strictly causal Day-70 feature table, (2) an audit of the sweep's uncertainty (forward vs LOSO,
per-granary, leave-one-granary-out, leave-one-year-out, drop-the-best-pairs). Writes causal70_sensitivity.csv and uncertainty_audit.csv; touches nothing else.

    python pipeline/build_causal70_features.py
    python pipeline/compare_causal70.py --data data --out data
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acts_transfer import Config                                   # noqa: E402
from acts_transfer.sweep import _boot_mean, _wilcoxon, run_sweep   # noqa: E402

HEADLINE = ["detrended_residual_transfer", "delta_two_stage_tradaboost_r2"]


def metrics(pairs):
    g = pairs.groupby(["strategy", "method"])
    return g.agg(n=("err_transfer", "size"), MAE=("err_transfer", "mean"), RMSE=("err_transfer", lambda e: float(np.sqrt(np.mean(np.square(e)))))).reset_index()


def sensitivity(ra, rb):
    ma, mb = metrics(ra["pairs"]), metrics(rb["pairs"])
    m = ma.merge(mb, on=["strategy", "method"], suffixes=("_main", "_causal70"))
    m["dMAE_kg_ha"], m["dRMSE_kg_ha"] = m.MAE_causal70 - m.MAE_main, m.RMSE_causal70 - m.RMSE_main
    keep = ["mean_diff_kg_ha", "ci95_low", "ci95_high", "cluster_ci95_low", "cluster_ci95_high", "wilcoxon_p_less", "passed"]
    pa = ra["pooled"].query("comparison == 'Delta_NT'")[["strategy", "method"] + keep]
    pb = rb["pooled"].query("comparison == 'Delta_NT'")[["strategy", "method"] + keep]
    m = m.merge(pa, on=["strategy", "method"]).merge(pb, on=["strategy", "method"], suffixes=("_main", "_causal70"))
    for r, tag in ((ra, "main"), (rb, "causal70")):
        gg = r["granary"].groupby(["strategy", "method"]).Delta_NT_gate.agg(gate_pass=lambda x: int((x < 0).sum()), gate_n="size").reset_index()
        m = m.merge(gg.rename(columns={"gate_pass": f"gate_pass_{tag}", "gate_n": f"gate_n_{tag}"}), on=["strategy", "method"])
    return m


def audit(pairs, cfg):
    rows = []
    for strat in ("loso", "forward"):
        for meth in HEADLINE:
            d = pairs[(pairs.strategy == strat) & (pairs.method == meth)].copy()
            d["diff"] = d.err_transfer - d.err_target_only
            d = d.dropna(subset=["diff"])
            if d.empty:
                continue
            lo, hi = _boot_mean(d["diff"].values, cfg.bootstrap_n, cfg.random_state)
            clo, chi = _boot_mean(d["diff"].values, cfg.bootstrap_n, cfg.random_state, cluster=d.granary.values)
            rows.append(dict(strategy=strat, method=meth, check="all pairs", detail=f"n={len(d)}", mean_diff=d["diff"].mean(), ci_lo=lo, ci_hi=hi, cluster_lo=clo, cluster_hi=chi, p_less=_wilcoxon(d["diff"].values)[1]))
            pg = d.groupby("granary")["diff"].mean()
            rows.append(dict(strategy=strat, method=meth, check="granaries improved", detail=f"{int((pg < 0).sum())} of {len(pg)}", mean_diff=float(pg.mean())))
            for g in sorted(d.granary.unique()):
                s = d[d.granary != g]["diff"].values
                rows.append(dict(strategy=strat, method=meth, check="leave-one-granary-out", detail=g, mean_diff=s.mean(), p_less=_wilcoxon(s)[1]))
            for y in sorted(d.group.unique()):
                s = d[d.group != y]["diff"].values
                rows.append(dict(strategy=strat, method=meth, check="leave-one-year-out", detail=str(int(y)), mean_diff=s.mean(), p_less=_wilcoxon(s)[1]))
            for k in (2, 5):
                s = d["diff"].sort_values().values[k:]                      # drop the k most favourable pairs
                lo, hi = _boot_mean(s, cfg.bootstrap_n, cfg.random_state)
                rows.append(dict(strategy=strat, method=meth, check=f"drop {k} most favourable pairs", detail=f"n={len(s)}", mean_diff=s.mean(), ci_lo=lo, ci_hi=hi, p_less=_wilcoxon(s)[1]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    cfg = Config()
    F = pd.read_csv(os.path.join(a.data, "transfer_decade_features.csv"))
    ra = run_sweep(pd.read_csv(os.path.join(a.data, "transfer_stage_dataset.csv")), F, "MADA", cfg)
    rb = run_sweep(pd.read_csv(os.path.join(a.data, "transfer_stage_dataset_causal70.csv")), F, "MADA", cfg)
    S, A = sensitivity(ra, rb), audit(ra["pairs"], cfg)
    S.round(4).to_csv(os.path.join(a.out, "causal70_sensitivity.csv"), index=False)
    A.round(4).to_csv(os.path.join(a.out, "uncertainty_audit.csv"), index=False)
    print("features main :", ra["meta"]["features"]); print("features causal:", rb["meta"]["features"])
    print(S[["strategy", "method", "n_main", "n_causal70", "dMAE_kg_ha", "dRMSE_kg_ha", "mean_diff_kg_ha_main", "mean_diff_kg_ha_causal70", "passed_main", "passed_causal70"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
