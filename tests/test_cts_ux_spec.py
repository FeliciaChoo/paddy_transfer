"""The CTS UX/UI spec: shared Overview landing page, six-layer All-Granary Overview map, granary-only Field Map,
branding, and the supervisor's feedback (distinct NDVI/EVI colours, explained yield-change graph, no status filters).

Run: python -m pytest tests/test_cts_ux_spec.py -q
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")

DATA = ROOT / "data"
needs_data = pytest.mark.skipif(not (DATA / "transfer_stage_dataset.csv").exists(), reason="needs the project data")

SIX_LAYERS = ["Reported Yield", "Annual Rainfall", "Mean Temperature", "Crop Greenness (EVI)", "Crop Greenness (NDVI)", "Operational Screening Condition"]
FIVE_LAYERS = SIX_LAYERS[:-1]


def _app(page=None, mode="KPKM Programme Manager", granary=None, validator_step=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["nav_mode"] = mode
    if page is not None:
        at.session_state["kpkm_page_idx"] = page
    if granary:
        at.session_state["granary"] = granary
    if validator_step:
        at.session_state["validator_step"] = validator_step
    return at.run()


def _text(at):
    return (" ".join(m.value for m in at.markdown) + " " + " ".join(c.value for c in at.caption)
            + " " + " ".join(str(m.value) for m in at.metric) + " " + " ".join(str(m.label) for m in at.metric))


# ------------------------------------------------------------------ A. shared Overview landing page
@needs_data
def test_the_shared_overview_introduces_cts_and_keeps_both_roles():
    at = _app(mode="Overview · National Yield & Health")
    assert not at.exception
    t = _text(at)
    assert "Cross-Farm Transfer System (CTS)" in t                             # the main title
    assert "monitor paddy performance across granaries" in t                   # the officer-focused introduction
    assert "review recommended management actions" in t
    assert "Monitor" in t and "Identify" in t and "Evidence" in t and "Review" in t   # the workflow line (See Evidence, per the redesign spec)
    assert "New to CTS?" in t                                                      # the role guidance stays, compactly
    assert "KPKM Programme Manager" in t and "Model Validator & Data Steward" in t
    labels = [b.label for b in at.button]
    assert any(b.startswith("Start with the All-Granary Overview") for b in labels)      # both roles keep their entry buttons
    assert any("Validator workspace" in b for b in labels)
    assert "Adaptive" not in t and "ACTS" not in t                             # no Adaptive claims, no old name


@needs_data
def test_the_duplicate_take_action_section_is_removed():
    at = _app(mode="Overview · National Yield & Health")
    assert not at.exception
    t = _text(at)
    assert "Take Action in a Role Workspace" not in t                          # the redundant second section is gone
    assert "Open KPKM Programme Manager Workspace" not in t                    # ... including its duplicate buttons
    assert "Open Model Validator & Data Steward Workspace" not in t


@needs_data
def test_the_yield_change_explanation_sits_below_the_graph_and_uses_verified_data():
    at = _app(mode="Overview · National Yield & Health")
    assert not at.exception
    t = _text(at)
    # chart 1 (annual yield trend) comes before the retitled anomaly chart; the causal title is gone
    assert "National Paddy Yield by Year" in t
    assert "Understanding Yield Variability: Weather and Crop Greenness Anomalies" in t
    assert "Why Did Yield Change? Weather vs. Crop Greenness" not in t
    assert "not an official national statistic" in t                          # the scope label is honest
    # the full-period five-part evidence breakdown, in order
    for probe in ("Yield 2017–2025", "Records (schemes × years)", "Largest annual rise", "Largest annual fall",
                  "What environmental factors were associated",
                  "Established — what the data shows", "Suggested by evidence — what may be related",
                  "Still unknown — what we need to find out"):
        assert probe in t, probe
    md = " ".join(m.value for m in at.markdown)
    assert md.index("What environmental") < md.index("Still unknown")
    # the latest-year highlight is supplementary, inside an expander; the statistics live in their own expander
    assert any("Supplementary: 2025 vs 2024" in x.label for x in at.expander)
    assert any("View Statistical Details" in x.label for x in at.expander)
    # no DSS/model content on this page section
    assert "What does the DSS model indicate" not in md and "Detrended Residual" not in md
    # 'Requires verification' labels without speculation
    assert "Requires verification" in md
    assert "yield-counting" not in md.lower() and "counting practice" not in md.lower()
    # the KPI cards quote the real full-period figures recomputed from the panel
    import pandas as pd
    raw = pd.read_csv(ROOT / "malaysia_granary_annual_by_granary.csv")
    ym = raw.groupby("Year")["Target_Yield"].mean()
    chg = ym.loc[2025] - ym.loc[2017]
    assert f"{chg:+,.0f} kg/ha" in t
    # full-period contributions follow the actual national formula (mean of 9) and are ranked by it
    base = raw[raw.Year == 2017].set_index("District")["Target_Yield"]
    cur = raw[raw.Year == 2025].set_index("District")["Target_Yield"]
    top = ((cur - base) / 9).sort_values(ascending=False)
    assert top.index[0] in md and f"{top.iloc[0]:+,.1f}" in md

@needs_data
def test_the_all_granary_overview_offers_all_six_map_layers_and_they_render():
    at = _app(page=-1)
    assert not at.exception
    radio = next(r for r in at.radio if "Colour map by" in r.label)
    # P1: Review Status is the default layer, followed by the five indicator layers (same six data layers)
    assert list(radio.options) == ["Review Status"] + FIVE_LAYERS and radio.value == "Review Status"
    for layer in ["Review Status"] + FIVE_LAYERS:
        at.radio(key="ov_colour").set_value(layer).run()
        assert not at.exception, layer                                         # every layer renders the national map
    at.radio(key="ov_colour").set_value("Crop Greenness (EVI)").run()          # a layer with a genuinely missing value
    assert not at.exception
    t = _text(at)
    assert "granaries have a Crop Greenness (EVI) value" in t                  # missing data is explained, never zeroed
    assert "grey" in t


@needs_data
def test_the_all_granary_overview_stays_a_separate_manager_page():
    at = _app(page=-1)
    assert not at.exception
    t = _text(at)
    assert "All-Granary Overview" in t                                         # distinct from the shared landing page
    assert any(m.label == "Granaries covered" for m in at.metric)              # national scope: all granaries
    frame = at.dataframe[0].value
    assert len(frame) == 9 and frame.Granary.nunique() == 9                    # every granary in the comparison table


@needs_data
def test_page_1_offers_exactly_the_five_indicator_layers():
    at = _app(page=0)
    assert not at.exception
    radio = next(r for r in at.radio if "Colour map by" in r.label)
    assert list(radio.options) == FIVE_LAYERS                                  # no Operational Screening Condition here
    for layer in FIVE_LAYERS:
        at.radio(key="p1_layer").set_value(layer).run()
        assert not at.exception, layer


@needs_data
def test_page_1_content_is_specific_to_the_selected_granary():
    for g in ("KADA", "IADA Rompin"):
        at = _app(page=0, granary=g)
        assert not at.exception, g
        t = _text(at)
        assert f"Suggested officer follow-up · {g}" in t, g
        labels = [m.label for m in at.metric]
        assert any(l.startswith("Yield") and "kg/ha" in l for l in labels), g    # short KPI titles; granary named in the banner
        assert any(l.startswith("Seasonal rainfall") for l in labels), g
        assert any(l.startswith("Mean temperature") for l in labels), g
        assert any(l.startswith("Yield vs national average") for l in labels), g        # national only as a labelled comparison


@needs_data
def test_changing_the_granary_refreshes_every_granary_specific_element():
    at = _app(page=0, granary="MADA")
    assert not at.exception
    at.session_state["granary"] = "IADA Pulau Pinang"
    at.run()
    assert not at.exception
    t = _text(at)
    assert "IADA Pulau Pinang · field map" in t                                # the map section follows
    assert "Suggested officer follow-up · IADA Pulau Pinang" in t              # the follow-up card follows
    assert any(m.label.startswith("Yield") and "kg/ha" in m.label for m in at.metric)   # the KPI cards follow
    assert "Investigating: <b>IADA Pulau Pinang</b>" in " ".join(m.value for m in at.markdown)


# ------------------------------------------------------------------ D. supervisor feedback: NDVI/EVI colours
def test_ndvi_and_evi_are_distinguishable_in_the_anomaly_chart():
    src = (ROOT / "dashboard" / "tab_overview.py").read_text(encoding="utf-8")
    block = src.split("candidate_cols = [")[1].split("]")[0]
    found = dict(re.findall(r'\("(EVI_mean|NDVI_mean)", "[^"]+", "(#[0-9a-fA-F]{6})"', block))
    assert found.get("EVI_mean") and found.get("NDVI_mean") and found["EVI_mean"] != found["NDVI_mean"]
    # the legend labels name the index, so the colours are also readable without relying on hue alone
    assert '"Crop Greenness (EVI)"' in src and '"Crop Greenness (NDVI)"' in src


# ------------------------------------------------------------------ E. no status-filter controls anywhere
@needs_data
@pytest.mark.parametrize("mode,page,step", [("KPKM Programme Manager", -1, None), ("KPKM Programme Manager", 0, None),
                                            ("Model Validator & Data Steward", None, 1)])
def test_no_status_or_state_filter_exists_on_any_page(mode, page, step):
    at = _app(page=page, mode=mode, validator_step=step)
    assert not at.exception
    assert not [m.label for m in at.multiselect]                               # no status filter controls
    assert not next((b for b in at.selectbox if b.label == "State"), None)     # no state filter either
    if mode == "KPKM Programme Manager" and page == -1:
        review = next(int(m.value) for m in at.metric if m.label == "Needs attention")
        data = next(int(m.value) for m in at.metric if m.label == "Verify figures")
        assert review + data <= 9                                             # all granaries and statuses counted, never filtered


# ------------------------------------------------------------------ F. the validator workspace is preserved
@needs_data
def test_the_validator_workspace_steps_still_render():
    for step in (1, 2, 3, 4):
        at = _app(mode="Model Validator & Data Steward", validator_step=step)
        assert not at.exception, step


# ------------------------------------------------------------------ F2. validator sidebar labels open the pages they name (UX-01)
VALIDATOR_NAV = {
    "Start Here": 0,
    "1 · Check Data Quality": 1,
    "2 · Check Granary Suitability": 2,
    "3 · Review Model Performance": 3,
    "4 · Review Validation & Sign-Off": 4,
}


@needs_data
def test_validator_sidebar_labels_map_to_their_named_steps():
    """Every sidebar label must set exactly the step the label names (real clicks, not preset state)."""
    from streamlit.testing.v1 import AppTest
    for label, expected_step in VALIDATOR_NAV.items():
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
        at.session_state["nav_mode"] = "Model Validator & Data Steward"
        at.run()
        btn = next((b for b in at.button if b.label == label), None)
        assert btn is not None, f"sidebar label missing: {label}"
        btn.click()
        at.run()
        assert at.session_state["validator_step"] == expected_step, label


@needs_data
def test_start_here_landing_is_reachable_after_task_4():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["nav_mode"] = "Model Validator & Data Steward"
    at.run()
    next(b for b in at.button if b.label == "4 · Review Validation & Sign-Off").click()
    at.run()
    t = " ".join(m.value for m in at.markdown)
    assert "Negative-Transfer Safeguard Gate" in t or "Review Validation & Sign-Off" in t      # really on Task 4
    next(b for b in at.button if b.label == "Start Here").click()
    at.run()
    t = " ".join(m.value for m in at.markdown)
    assert "Model Validation Overview" in t                                                   # the landing page itself


@needs_data
@pytest.mark.parametrize("label,marker", [
    ("1 · Check Data Quality", "Quality & Forecast Readiness Scorecard"),                     # Task 1 renders the scorecard + coverage map
    ("2 · Check Granary Suitability", "Suitability"),                                          # Task 2 renders the domain audit
    ("3 · Review Model Performance", "Model Performance"),                                     # Task 3 renders the benchmark audit
    ("4 · Review Validation & Sign-Off", "Negative-Transfer Safeguard Gate"),                  # Task 4 renders the sign-off
])
def test_clicking_each_validator_task_opens_that_task_page(label, marker):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["nav_mode"] = "Model Validator & Data Steward"
    at.run()
    next(b for b in at.button if b.label == label).click()
    at.run()
    t = " ".join(m.value for m in at.markdown) + " " + " ".join(m.label for m in at.metric)
    assert marker in t, f"{label} did not open its page (missing: {marker})"


@needs_data
def test_validator_next_buttons_agree_with_the_sidebar_steps():
    from streamlit.testing.v1 import AppTest
    """The in-page Next/Back buttons must move by exactly one step, consistent with the sidebar numbering."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["nav_mode"] = "Model Validator & Data Steward"
    at.run()
    next(b for b in at.button if b.label == "1 · Check Data Quality").click()
    at.run()
    for expected in (2, 3, 4):
        nxt = next(b for b in at.button if b.label.startswith("Next:"))
        nxt.click()
        at.run()
        assert at.session_state["validator_step"] == expected, expected
    back = next(b for b in at.button if b.label.startswith("← Back"))
    back.click()
    at.run()
    assert at.session_state["validator_step"] == 3


# ------------------------------------------------------------------ F3. safety-gate KPI is not mistaken for approval (UX-04)
@needs_data
def test_national_overview_kpi_separates_safety_gate_from_governance_approval():
    at = _app(mode="Overview · National Yield & Health")
    labels = [m.label for m in at.metric]
    assert "Safety-Gate Passed" in labels
    assert "Verified AI Models" not in labels                                  # the old misleading label is gone
    k5 = next(m for m in at.metric if m.label == "Safety-Gate Passed")
    help_txt = str(k5.help or "")
    assert "not Validator approval" in help_txt or "not a Validator approval" in help_txt
    assert "Delta_NT" in help_txt or "automated" in help_txt.lower()
