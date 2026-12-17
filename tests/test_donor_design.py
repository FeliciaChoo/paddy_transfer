"""The donor-agnostic benchmark: the job lists, the donor averaging, the per-donor table and the resume logic. Synthetic data, no model is fitted.   python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from acts_transfer import sweep as S   # noqa: E402

GS = ["A", "B", "C", "D"]
Y = pd.DataFrame([dict(District=g, Year=2017 + i) for g in GS for i in range(5)])


def test_logo_has_one_job_per_granary_and_pools_all_the_others():
    jobs = S.donor_jobs(Y, "logo")
    assert len(jobs) == len(GS) and sorted(t for _, _, t in jobs) == GS
    assert all(t not in srcs and sorted(srcs + [t]) == GS for _, srcs, t in jobs)       # no leakage of the target into its own source pool


def test_pairs_has_every_ordered_pair_and_no_self_pair():
    jobs = S.donor_jobs(Y, "pairs")
    assert len(jobs) == len(GS) * (len(GS) - 1)
    assert all(srcs == [lab] and lab != t for lab, srcs, t in jobs) and len({(l, t) for l, _, t in jobs}) == len(jobs)
    assert [j[0] for j in S.donor_jobs(Y, "pairs", ["B"])] == ["B"] * (len(GS) - 1)      # a chunk of donors


def _fake_pairs(donors=("D1", "D2", "D3"), target="T", seasons=(2019, 2020)):
    rows = []
    for d, bias in zip(donors, (10.0, 20.0, 30.0)):
        for g in seasons:
            rows.append(dict(strategy="loso", source=d, granary=target, group=g, method="m", y_true=5000.0, err_transfer=300.0 + bias, err_target_only=500.0,
                             err_source_only=700.0 + bias, err_persistence=350.0))
    return pd.DataFrame(rows)


def test_donor_averaging_gives_one_row_per_target_season_and_does_not_multiply_the_sample():
    P = _fake_pairs()
    A = S.average_over_donors(P)
    assert len(P) == 6 and len(A) == 2 and (A.n_donors == 3).all()                         # 3 donors x 2 seasons -> 2 observations, not 6
    assert np.allclose(A.err_transfer, 320.0) and np.allclose(A.err_source_only, 720.0)    # mean over donors
    assert np.allclose(A.err_target_only, 500.0) and np.allclose(A.err_persistence, 350.0) # donor-independent baselines are kept as they are


def test_by_donor_table_reports_each_donor_against_both_baselines():
    t = S.by_donor_table(_fake_pairs()).set_index("source")
    assert np.allclose(t.mean_vs_target_only, [-190.0, -180.0, -170.0]) and np.allclose(t.mean_vs_persistence, [-40.0, -30.0, -20.0])


def test_run_donor_design_checkpoints_resumes_and_respects_the_time_budget(tmp_path, monkeypatch):
    calls = []

    def fake(Y_, F_, srcs, label, tgt, feats, cfg, methods):
        calls.append((label, tgt))
        row = dict(strategy="loso", source=label, granary=tgt, group=2019, method="m", y_true=1.0, err_transfer=1.0, err_target_only=2.0, err_source_only=3.0, err_persistence=2.0)
        return [row], [dict(strategy="loso", source=label, granary=tgt, method="m")]

    monkeypatch.setattr(S, "evaluate_one", fake)
    monkeypatch.setattr(S, "stage_features", lambda y: ["f"])
    pp, gp = str(tmp_path / "p.csv"), str(tmp_path / "g.csv")
    r1 = S.run_donor_design(Y, None, "logo", pairs_path=pp, granary_path=gp, budget=-1)          # a budget already spent: nothing runs, nothing is lost
    assert r1["n_done"] == 0 and r1["n_pending"] == len(GS) and not calls
    r2 = S.run_donor_design(Y, None, "pairs", sources=["A"], pairs_path=pp, granary_path=gp)     # a chunk
    assert r2["n_done"] == 3 and r2["n_pending"] == 0 and len(calls) == 3
    r3 = S.run_donor_design(Y, None, "pairs", sources=["A", "B"], pairs_path=pp, granary_path=gp)  # resumes: A is not run again
    assert r3["n_done"] == 6 and len(calls) == 6 and {c[0] for c in calls[3:]} == {"B"}
    assert pd.read_csv(pp).groupby(["source", "granary"]).ngroups == 6


def test_combine_uses_averaging_only_for_the_pairs_design():
    P = _fake_pairs()
    c = S.combine_donor_design(P, "pairs")
    assert len(c["averaged"]) == 2 and c["by_donor"] is not None and c["n_jobs"] == 3
    c2 = S.combine_donor_design(P, "logo")
    assert len(c2["averaged"]) == len(P) and c2["by_donor"] is None
