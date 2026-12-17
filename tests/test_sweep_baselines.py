"""The benchmark keeps the Season Trend and Target Mean errors next to every method and compares each method with them (and still reads older result files)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from acts_transfer import sweep as S   # noqa: E402


def _pairs(with_new=True):
    rng = np.random.default_rng(1)
    rows = []
    for g in ("A", "B", "C"):
        for yr in range(2019, 2026):
            r = dict(strategy="forward", source="D", granary=g, group=yr, method="m", y_true=5000.0, err_transfer=300 + rng.normal(0, 20), err_target_only=500.0,
                     err_source_only=700.0, err_persistence=350.0)
            if with_new:
                r.update(err_season_trend=400.0, err_target_mean=600.0)
            rows.append(r)
    return pd.DataFrame(rows)


def test_pooled_comparisons_include_season_trend_and_target_mean_when_they_were_saved():
    p = S.pool_pairs(_pairs(True))
    assert {"Delta_NT", "Delta_DS", "vs persistence", "vs season trend", "vs target mean"} == set(p.comparison)
    r = p[p.comparison == "vs season trend"].iloc[0]
    assert r.n_pairs == 21 and abs(r.mean_diff_kg_ha + 100) < 25 and not r.passed                    # ~ 300 - 400; only Delta_NT can carry the 'passed' flag


def test_older_result_files_without_the_two_columns_still_pool():
    p = S.pool_pairs(_pairs(False))
    assert set(p.comparison) == {"Delta_NT", "Delta_DS", "vs persistence"}


def test_donor_averaging_keeps_the_new_baselines_as_they_are():
    P = pd.concat([_pairs(True).assign(source=s) for s in ("D1", "D2")], ignore_index=True)
    A = S.average_over_donors(P)
    assert len(A) == 21 and (A.err_season_trend == 400.0).all() and (A.err_target_mean == 600.0).all() and (A.n_donors == 2).all()
