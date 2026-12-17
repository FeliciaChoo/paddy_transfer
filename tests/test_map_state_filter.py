"""Page 1 (Granary Field Map) shows only the selected granary; the status tiers, the field register and the coverage
controls live on the Validator Step 1 view, where the national data-quality audit needs them. No state or status filter
exists anywhere: nothing can hide a granary."""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

needs_data = pytest.mark.skipif(not (ROOT / "data" / "transfer_stage_dataset.csv").exists(), reason="project data not present")


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)


def _manager_map_page():
    at = _app()
    at.session_state["nav_mode"] = "KPKM Programme Manager"
    at.session_state["kpkm_page_idx"] = 0
    return at.run()


def _validator_step1():
    at = _app()
    at.session_state["nav_mode"] = "Model Validator & Data Steward"
    at.session_state["validator_step"] = 1
    return at.run()


@needs_data
def test_the_manager_page_has_no_state_or_status_filter_and_no_register():
    at = _manager_map_page()
    assert not at.exception
    assert next((b for b in at.selectbox if b.label == "State"), None) is None            # the State box is gone
    assert not [m.label for m in at.multiselect]                                           # no status filter
    assert not [b.label for b in at.button if "Show all" in b.label]                       # no view-reset button on the manager page


@needs_data
def test_the_manager_page_keeps_every_granary_reachable_without_filters():
    at = _manager_map_page()
    assert not at.exception
    for g in ("KADA", "MADA", "IADA Rompin"):
        at.session_state["granary"] = g
        at.run()
        assert not at.exception
        md = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
        assert any("Investigating:" in m.value and g in m.value for m in at.markdown), g   # the banner always says which granary
        assert f"Review a paddy field · {g}" in md, g                                      # and the follow-up card follows it
        assert not [b for b in at.selectbox if b.label == "State"]


@needs_data
def test_the_validator_view_keeps_the_national_register_and_status_tier_strip():
    at = _validator_step1()
    assert not at.exception
    strip = {m.label: int(m.value) for m in at.metric if m.label in ("▲ Priority review", "◇ Data to verify", "✔ Routine monitoring")}
    assert len(strip) == 3 and sum(strip.values()) == 9                                     # every granary in exactly one tier
    assert not [m.label for m in at.multiselect]                                            # no status filter here either
    md = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "Status is assigned by CTS rules" in md                                          # statuses are shown, not selected
