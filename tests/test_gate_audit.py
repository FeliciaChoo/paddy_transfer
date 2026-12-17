"""The per-granary gate audit: a read-only view of the safeguard gate (no rule is added).   python -m pytest tests -q"""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from acts_transfer import gate_audit as GA   # noqa: E402
from acts_transfer.config import Config      # noqa: E402


def test_first_failed_reads_the_conditions_in_the_order_given():
    order = ("a", "b", "c")
    assert GA.first_failed({"a": True, "b": False, "c": False}, order) == "b"
    assert GA.first_failed({"a": True, "b": True, "c": True}, order) == ""
    assert GA.first_failed({}, order) == ""                                                    # a condition that was not evaluated does not count as failed


def test_the_strict_gate_only_adds_conditions_to_the_default_gate():
    assert set(GA.DEFAULT_CONDITIONS) <= set(GA.DEFAULT_CONDITIONS + GA.STRICT_EXTRA) and len(GA.STRICT_EXTRA) == 3
    assert "4 at least" not in " ".join(GA.DEFAULT_CONDITIONS)                                 # the 5-season rule is a strict-mode condition, not a default one


@pytest.mark.slow
def test_the_audit_matches_the_stored_gate_decision_for_all_nine_granaries():
    from acts_transfer.automl_runner import _load_precomputed
    f = ROOT / "data" / "transfer_stage_dataset.csv"
    mt = os.path.getmtime(f)
    names = sorted(pd.read_csv(f).District.unique())
    payloads = {g: _load_precomputed(g, mt) for g in names}
    assert all(v is not None for v in payloads.values())
    t = GA.gate_audit(payloads, Config()).set_index("granary")
    assert list(t.index) == names and len(t) == 9
    for g in names:
        stored = payloads[g]["choice"]
        assert bool(t.loc[g, "default_gate_passed"]) == bool(stored["transfer_supported"]), g       # same decision the AutoML step recorded
        assert t.loc[g, "default_selected"] == stored["selected"], g
        assert (not t.loc[g, "strict_gate_passed"]) or t.loc[g, "default_gate_passed"], g           # the strict gate can only remove approvals, never add them
        assert t.loc[g, "default_gate_passed"] == (t.loc[g, "default_first_failed"] == ""), g       # a granary fails exactly when some condition failed
        assert t.loc[g, "seasons_compared"] >= 1 and 0 < t.loc[g, "max_donor_auc"] < 1, g
