"""The early-season lead-time constraint, enforced in code: only vegetative (0-40 d) and reproductive (40-70 d) Cycle-1 stage features, plus the two static
covariates, may enter the model matrix. No ripening (*_rip), Cycle-2 (C2_*), or green-up / peak timing column ever reaches a model.   python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from acts_transfer.sweep import build_bundle, stage_features   # noqa: E402

FORBIDDEN = ("_rip", "C2_", "Greenup_Decade", "Peak_Decade")


def _table(n_years=9):
    rng = np.random.default_rng(0)
    cols = ["C1_EVI_veg", "C1_MNDWI_veg", "C1_EVI_rep", "C1_Rain_mm_rep", "C1_EVI_rip", "C1_Solar_MJ_rip", "C2_EVI_veg", "C2_EVI_rep", "C2_EVI_rip",
            "C1_Greenup_Decade", "C1_Peak_Decade", "C2_Greenup_Decade", "Soil_pH", "Optical_Valid_Fraction"]
    rows = [dict(District=g, Year=2017 + i, Yield_kg_ha=4000 + 100 * i + 50 * j, **{c: rng.normal() for c in cols})
            for j, g in enumerate(["MADA", "KADA"]) for i in range(n_years)]
    return pd.DataFrame(rows)


def test_no_late_cycle2_or_timing_column_is_a_model_feature():
    feats = stage_features(_table())
    assert feats and not [f for f in feats if any(k in f for k in FORBIDDEN)]
    assert {"Soil_pH", "Optical_Valid_Fraction"} <= set(feats)


def test_the_model_matrix_of_a_bundle_contains_no_forbidden_column():
    Y = _table()
    b, used = build_bundle(Y, ["MADA"], "KADA", stage_features(Y), floor=1.0)
    assert used and not [f for f in used if any(k in f for k in FORBIDDEN)]


def test_the_real_stage_table_is_also_clean_when_present():
    p = ROOT / "data" / "transfer_stage_dataset.csv"
    if not p.exists():
        return
    Y = pd.read_csv(p)
    assert any(c.endswith("_rip") for c in Y.columns)          # the columns exist in the table, so this test is meaningful
    assert not [f for f in stage_features(Y) if any(k in f for k in FORBIDDEN)]
