"""
run_benchmark_sweep.py -- PACE V4 Step 1 (Discover): ONE entry point for the fixed-donor and the donor-agnostic benchmarks. Every design uses the same protocol, methods,
features, weight floor and out-of-fold splits (acts_transfer/sweep.py::evaluate_one), so the numbers are directly comparable.

  --design fixed   (default) one fixed donor (--source, default MADA) transferred to every other granary. Writes data/benchmark_sweep_{pairs,pooled,granary,suitability}.csv
  --design logo    leave-one-granary-out: every granary is a target once and ALL other granaries are pooled as the source. No donor is chosen.
  --design pairs   every ordered donor -> target pair. The donor is a factor; the pooled test first averages over donors per target-season.
                   (logo and pairs write data/benchmark_donor_{design}_{pairs,granary,pooled}.csv, plus _pairs_averaged / _by_donor for 'pairs')

    python pipeline/run_benchmark_sweep.py --data data --out data
    python pipeline/run_benchmark_sweep.py --design logo --data data --out data
    python pipeline/run_benchmark_sweep.py --design pairs --sources "MADA,KADA" --budget 240      # run in chunks; it resumes
    python pipeline/run_benchmark_sweep.py --design pairs --combine                               # pool what is finished

See acts_transfer/sweep.py for the protocol.
"""
import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acts_transfer import Config                                                                      # noqa: E402
from acts_transfer.sweep import combine_donor_design, run_donor_design, run_sweep                       # noqa: E402

SHOW = ["method", "n_pairs", "mean_diff_kg_ha", "ci95_low", "ci95_high", "wilcoxon_p_less", "pct_pairs_transfer_better", "passed"]


def _load(a):
    return (pd.read_csv(os.path.join(a.data, "transfer_stage_dataset.csv")), pd.read_csv(os.path.join(a.data, "transfer_decade_features.csv")))


def run_fixed(a):
    Y, F = _load(a)
    t = time.time()
    res = run_sweep(Y, F, a.source, Config(), progress=lambda i, n, g: print(f"[{i + 1}/{n}] {g}", flush=True))
    for k in ("pairs", "pooled", "granary", "suitability"):
        res[k].round(4).to_csv(os.path.join(a.out, f"benchmark_sweep_{k}.csv"), index=False)
    print(f"done in {time.time() - t:.0f}s: {len(res['pairs'])} method-pairs over {res['meta']['n_targets']} target granaries")
    p = res["pooled"]
    print(p[(p.strategy == "loso") & (p.comparison == "Delta_NT")][SHOW].round(3).to_string(index=False))


def _paths(a):
    return tuple(os.path.join(a.out, f"benchmark_donor_{a.design}_{k}.csv") for k in ("pairs", "granary"))


def run_donor(a):
    Y, F = _load(a)
    pp, gp = _paths(a)
    srcs = [s.strip() for s in a.sources.split(",")] if a.sources else None
    r = run_donor_design(Y, F, a.design, Config(), sources=srcs, pairs_path=pp, granary_path=gp, budget=a.budget,
                         progress=lambda i, n, lab: print(f"  [{i + 1}/{n} pending] {lab}", flush=True))
    print(f"{r['n_done']} source->target jobs finished, {r['n_pending']} still pending" + ("  -> re-run to resume" if r["n_pending"] else ""))


def combine(a):
    pp, _ = _paths(a)
    c = combine_donor_design(pd.read_csv(pp), a.design, Config())
    base = os.path.join(a.out, f"benchmark_donor_{a.design}_")
    c["pooled"].round(4).to_csv(base + "pooled.csv", index=False)
    c["averaged"].round(4).to_csv(base + "pairs_averaged.csv", index=False)
    if c["by_donor"] is not None:
        c["by_donor"].round(1).to_csv(base + "by_donor.csv", index=False)
    print(f"{a.design}: {c['n_jobs']} source->target jobs, {len(c['averaged'])} rows in the pooled test")
    p = c["pooled"]
    print(p[(p.strategy == "loso") & (p.comparison == "Delta_NT")][SHOW].round(3).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--design", default="fixed", choices=["fixed", "logo", "pairs"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data")
    ap.add_argument("--source", default="MADA", help="fixed design only: the donor")
    ap.add_argument("--sources", default="", help="pairs design: comma-separated donors for this chunk (default: all)")
    ap.add_argument("--budget", type=float, default=240, help="logo/pairs: seconds before the run stops cleanly and can be resumed")
    ap.add_argument("--combine", action="store_true", help="logo/pairs: pool the finished jobs and write the result tables")
    a = ap.parse_args(argv)
    if a.design == "fixed":
        run_fixed(a)
    else:
        combine(a) if a.combine else run_donor(a)


if __name__ == "__main__":
    main()
