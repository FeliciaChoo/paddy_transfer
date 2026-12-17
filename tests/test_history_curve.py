"""The history curve: error against the number of prior target seasons, from forward folds only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from history_curve import history_curve   # noqa: E402


def _pairs():
    rows = []
    for g in ("A", "B"):
        for yr in range(2019, 2026):
            for strat in ("forward", "loso"):
                rows.append(dict(strategy=strat, granary=g, group=yr, method="m", err_transfer=100.0 + (yr - 2019) * 10, err_target_only=300.0, err_persistence=150.0,
                                 err_season_trend=200.0, err_target_mean=250.0, err_source_only=400.0))
    return pd.DataFrame(rows)


def test_the_curve_runs_from_two_to_eight_prior_seasons_and_uses_forward_folds_only():
    t = history_curve(_pairs())
    m = t[t.series == "m"].set_index("n_prior_seasons")
    assert list(m.index) == [2, 3, 4, 5, 6, 7, 8] and (m.n == 2).all()                       # 2 granaries per point; the loso rows are not used
    assert np.allclose(m.MAE_kg_ha, [100, 110, 120, 130, 140, 150, 160])
    assert list(m.test_year) == [2019, 2020, 2021, 2022, 2023, 2024, 2025]                      # one test year per history length: the two are confounded, and the table says so
    assert np.allclose(m.mean_diff_vs_target_only, m.MAE_kg_ha - 300) and np.allclose(m.mean_diff_vs_persistence, m.MAE_kg_ha - 150)


def test_the_baselines_are_listed_once_per_history_length():
    t = history_curve(_pairs())
    assert {"baseline: persistence", "baseline: season_trend", "baseline: target_mean", "baseline: target_only", "baseline: source_only"} <= set(t.series)
    assert (t[t.series == "baseline: persistence"].MAE_kg_ha == 150.0).all() and len(t[t.series == "baseline: persistence"]) == 7
