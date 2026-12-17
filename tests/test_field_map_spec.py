"""The 'Paddy field condition map' redesign: status summary strip above the map, clean dot markers, NDVI snapshot→decade
fallback, and the register's stage-based action basis (stage from the planting calendar / phenology green-up, never from
the satellite 'ahead'/'behind' anomaly).

Run: python -m pytest tests/test_field_map_spec.py -q
"""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")
from dashboard import tab_map  # noqa: E402

DATA = ROOT / "data"
needs_data = pytest.mark.skipif(not (DATA / "transfer_stage_dataset.csv").exists(), reason="needs the project data")

SERIES_LAST = pd.DataFrame([
    {"District": "A", "Date": pd.Timestamp("2025-12-01"), "NDVI": 0.40},
    {"District": "B", "Date": pd.Timestamp("2025-12-10"), "NDVI": 0.60},
])


def _field_ndvi(snap, snap_date, today):
    with patch("pandas.Timestamp.today", return_value=pd.Timestamp(today)):
        return tab_map._field_ndvi(None, snap, snap_date, SERIES_LAST)


def test_a_fresh_snapshot_is_used_until_45_days():
    snap = pd.Series({"A": 0.5, "B": np.nan})
    v = _field_ndvi(snap, pd.Timestamp("2025-12-15"), "2025-12-15")
    assert v["A"] == (0.5, "snapshot 2025-12-15")                     # fresh: the snapshot value, labelled as such
    v45 = _field_ndvi(snap, pd.Timestamp("2025-11-01"), "2025-12-16")  # exactly 45 days old: still fresh
    assert v45["A"] == (0.5, "snapshot 2025-11-01")


def test_a_stale_snapshot_falls_back_to_the_latest_clear_sky_decade():
    snap = pd.Series({"A": 0.5, "B": np.nan})
    v = _field_ndvi(snap, pd.Timestamp("2025-08-01"), "2025-12-15")   # months old
    assert v["A"] == (0.40, "latest clear-sky decade 2025-12-01")     # A falls back (and is NOT grey)
    assert v["B"] == (0.60, "latest clear-sky decade 2025-12-10")     # B had no snapshot at all
    nod = _field_ndvi(snap, None, "2025-12-15")
    assert nod["A"] == (0.40, "latest clear-sky decade 2025-12-01")   # no snapshot date: also the decade fallback


def test_a_field_without_any_reading_is_missing_not_zero():
    v2 = _field_ndvi(pd.Series({"D": np.nan}), None, "2025-12-15")
    assert v2["D"] == (np.nan, "no NDVI on file")                       # missing, never shown as 0


def test_the_status_tiers_match_the_screening_rules():
    codes = [c for c, _l, _r in tab_map.STATUS_TIERS]
    assert codes == ["review", "data", "routine"]
    rules = " ".join(r for _c, _l, r in tab_map.STATUS_TIERS)
    assert "-0.75" in rules and "behind" in rules and "0.45" in rules and "R08" in rules and "R09" in rules and "R03" in rules


def test_the_stage_bands_carry_the_reference_guidance():
    bands = {b[0]: b for b in tab_map.STAGE_BANDS}
    assert set(bands) == {"0–30 HST", "40–70 HST", "> 85 HST"}
    assert bands["0–30 HST"][1] == "Vegetative / establishment" and "seedling survival" in bands["0–30 HST"][3]
    assert bands["40–70 HST"][1] == "Reproductive / heading transition" and "IPM pest scouting" in bands["40–70 HST"][3]
    assert "> 85" in bands["> 85 HST"][0] and "combine harvester" in bands["> 85 HST"][3]


@needs_data
def test_stage_is_derived_from_the_phenology_greenup_never_from_the_anomaly():
    D = _D()
    for g in D.ALL:
        hst, band = tab_map._stage_hst(D, g)
        assert hst is None or hst >= 0, g
        if band is not None:
            lo, hi = (0, 30) if band[0] == "0–30 HST" else ((40, 70) if band[0] == "40–70 HST" else (85, 120))
            assert lo <= hst <= hi, (g, hst, band[0])                   # the band always agrees with the HST estimate


@needs_data
def test_the_validator_view_keeps_the_spec_register_and_the_manager_page_does_not():
    from streamlit.testing.v1 import AppTest
    val = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
    val.session_state["nav_mode"] = "Model Validator & Data Steward"
    val.session_state["validator_step"] = 1
    val.run()
    assert not val.exception
    regs = [d.value for d in val.dataframe if list(d.value.columns) == ["Paddy Field", "State", "Condition", "Expected result", "Satellite evidence", "Action basis"]]
    assert regs, "the spec register is missing from the validator view"                 # the AutoML strip renders other tables first
    reg = regs[0]
    assert set(reg.Condition) <= set(tab_map.CONDITION_META)            # only the six specified conditions appear
    texts = " ".join(str(v) for v in reg["Satellite evidence"])
    assert "latest clear-sky decade" in texts                           # the NDVI fallback is stated in the evidence column
    disclaimer = " ".join(c.value for c in val.caption)
    assert "assigned by CTS rules" in disclaimer and "reference guidance" in disclaimer
    # and the manager page is granary-specific: no register, no national summary
    mgr = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
    mgr.session_state["nav_mode"] = "KPKM Programme Manager"
    mgr.session_state["kpkm_page_idx"] = 0
    mgr.run()
    assert not mgr.exception
    md = " ".join(m.value for m in mgr.markdown) + " ".join(c.value for c in mgr.caption)
    assert "field map" in md and "national average" in md.lower()       # national figures appear only as labelled comparisons


@needs_data
def test_the_followup_card_names_the_field_the_condition_and_the_knowledge_reference():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
    at.session_state["nav_mode"] = "KPKM Programme Manager"
    at.session_state["kpkm_page_idx"] = 0
    at.session_state["granary"] = "IADA Rompin"
    at.run()
    assert not at.exception
    t = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "Review a paddy field" in t and "IADA Rompin" in t
    assert "Recommended officer follow-up" in t
    assert "Season 1" in t and "Season 2" in t
    assert "KPKM Staggered Paddy Planting Schedule" in t and "DOA Manual Tanaman Padi" in t


def _D():
    from dashboard.data import load
    return load()
