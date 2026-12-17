"""Writes results/gate_audit.csv: for every granary, which safeguard-gate conditions passed or failed, under the default and the stricter gate.
Needs the AutoML cache to be current (python pipeline/precompute_automl.py).     python pipeline/export_gate_audit.py"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acts_transfer.automl_runner import _load_precomputed          # noqa: E402
from acts_transfer.gate_audit import gate_audit                     # noqa: E402

if __name__ == "__main__":
    f = os.path.join("data", "transfer_stage_dataset.csv")
    mt = os.path.getmtime(f)
    names = sorted(pd.read_csv(f).District.unique())
    payloads = {g: _load_precomputed(g, mt) for g in names}
    stale = [g for g, v in payloads.items() if v is None]
    if stale:
        sys.exit(f"the AutoML cache is stale or missing for {stale}: run  python pipeline/precompute_automl.py  first")
    t = gate_audit(payloads)
    os.makedirs("results", exist_ok=True)
    t.to_csv(os.path.join("results", "gate_audit.csv"), index=False)
    print(t[["granary", "best_transfer", "seasons_compared", "delta_nt_kg_ha", "delta_nt_baseline", "max_donor_auc", "default_gate_passed", "default_first_failed", "strict_gate_passed"]].to_string(index=False))
