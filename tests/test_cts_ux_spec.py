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

SIX_LAYERS = ["Reported Yield", "Seasonal Rainfall", "Mean Temperature", "Crop Greenness (EVI)", "Crop Greenness (NDVI)", "Operational Screening Condition"]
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
    assert "transfer learning" in t and "paddy yield prediction" in t          # the concise introduction
    assert "KPKM Programme Managers" in t and "evidence-based decisions" in t  # its purpose
    assert "New to CTS? Choose where to start." in t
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
    assert "Why Did Yield Change? Weather vs. Crop Greenness Trends" in t      # the graph title is retained
    # the full-period five-part evidence breakdown, in order
    for probe in ("Yield 2017–2025", "Granaries · observations", "Largest annual rise", "Largest annual fall",
                  "Where did the 2017–2025 change come from", "What environmental factors were associated",
                  "Established — what the data shows", "Suggested by evidence — what may be related",
                  "Still unknown — what we need to find out"):
        assert probe in t, probe
    md = " ".join(m.value for m in at.markdown)
    assert md.index("Where did the 2017–2025 change") < md.index("What environmental") < md.index("Still unknown")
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
    assert list(radio.options) == SIX_LAYERS                                   # all six filters, exactly once
    for layer in SIX_LAYERS:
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
        assert f"Review a paddy field · {g}" in t, g
        labels = [m.label for m in at.metric]
        assert any(l.startswith(f"{g} · Yield") for l in labels), g
        assert any(l.startswith(f"{g} · Seasonal rainfall") for l in labels), g
        assert any(l.startswith(f"{g} · Mean temperature") for l in labels), g
        assert any(l.startswith(f"{g} vs national") for l in labels), g        # national only as a labelled comparison


@needs_data
def test_changing_the_granary_refreshes_every_granary_specific_element():
    at = _app(page=0, granary="MADA")
    assert not at.exception
    at.session_state["granary"] = "IADA Pulau Pinang"
    at.run()
    assert not at.exception
    t = _text(at)
    assert "IADA Pulau Pinang · field map" in t                                # the map section follows
    assert "Review a paddy field · IADA Pulau Pinang" in t                     # the follow-up card follows
    assert any(m.label.startswith("IADA Pulau Pinang · Yield") for m in at.metric)   # the KPI cards follow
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
        review = next(int(m.value) for m in at.metric if m.label == "▲ Priority review")
        data = next(int(m.value) for m in at.metric if m.label == "◇ Data to verify")
        with_yield = next(int(m.value) for m in at.metric if m.label == "With 2025 yield data")
        assert review + data <= with_yield <= 9 and with_yield == 9           # all granaries and statuses shown, counted, not filtered


# ------------------------------------------------------------------ F. the validator workspace is preserved
@needs_data
def test_the_validator_workspace_steps_still_render():
    for step in (1, 2, 3, 4):
        at = _app(mode="Model Validator & Data Steward", validator_step=step)
        assert not at.exception, step
