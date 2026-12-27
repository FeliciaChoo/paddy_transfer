"""The dashboard map: the granary metadata, the tooltip, the colour classes, the screening conditions, the map page and the data table behind it (current tab_map API).
Run: python -m pytest tests/test_map_v9.py -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")
from dashboard import tab_map            # noqa: E402

DATA = ROOT / "data"
STAGE = DATA / "transfer_stage_dataset.csv"
needs_data = pytest.mark.skipif(not STAGE.exists(), reason="needs data/transfer_stage_dataset.csv")
EAST = {"KADA": "Kelantan", "KETARA": "Terengganu", "IADA Kemasin Semerak": "Kelantan", "IADA Rompin": "Pahang"}
WEST = {"MADA": "Kedah & Perlis", "IADA Pulau Pinang": "Pulau Pinang", "IADA Kerian": "Perak", "IADA Seberang Perak": "Perak", "IADA Barat Laut Selangor": "Selangor"}


def _row(name, **kw):
    meta = tab_map.GRANARY_META[name]
    r = {"District": name, "State": meta["state"], "Condition": "Routine monitoring", "Yield_t_ha": 4.2, "Yield_kg_ha": 4200.0, "Optical_Valid_Fraction": 0.5,
         "Last_NDVI": 0.62, "Season_1_Window": meta["s1"], "Season_2_Window": meta["s2"]}
    r.update(kw)
    return r


@needs_data
def test_every_granary_in_the_data_has_a_marker_position_a_state_and_two_planting_windows():
    names = set(pd.read_csv(STAGE).District)
    assert len(names) == 9 and names <= set(tab_map.GRANARY_META)                                   # spelled as in the data (KETARA, not IADA KETARA)
    for g in names:
        m = tab_map.GRANARY_META[g]
        assert 1 <= m["coords"][0] <= 7 and 99 <= m["coords"][1] <= 105, g                           # Peninsular Malaysia
        assert m["state"] not in ("", "Malaysia") and m["s1"] and m["s2"], g


def test_the_east_coast_and_west_coast_granaries_sit_where_chapter_3_puts_them():
    for g, state in {**EAST, **WEST}.items():
        assert tab_map.GRANARY_META[g]["state"] == state, g
    assert all(tab_map.GRANARY_META[g]["coords"][1] > 102 for g in EAST)                              # the Northeast Monsoon side
    assert all(tab_map.GRANARY_META[g]["coords"][1] < 102 for g in WEST)


def test_marker_positions_are_the_specified_ones_and_the_ketara_alias_agrees():
    assert tab_map.GRANARY_META["IADA Barat Laut Selangor"]["coords"] == [3.55, 101.10]               # the specified position, not a pixel centre
    assert tab_map.GRANARY_META["KETARA"] == tab_map.GRANARY_META["IADA KETARA"]
    assert "Blocks" in tab_map.GRANARY_META["IADA Barat Laut Selangor"]["s1"]


def test_the_tooltip_carries_its_fields_and_escapes_text():
    h = tab_map._build_tooltip(_row("MADA", District="A<b>", State="Kedah & Perlis", Season_1_Window="Mar – Jul", Season_2_Window="Sep – Jan"), 2024)
    for part in ("4.20 t/ha (4,200 kg/ha)", "50.0%", "0.62", "Annual Yield (2024)", "S1 Mar – Jul", "S2 Sep – Jan", "Routine monitoring", "Kedah &amp; Perlis", "A&lt;b&gt;"):
        assert part in h, part
    assert "A<b>" not in h
    assert "No reference" in tab_map._build_tooltip(_row("MADA", Yield_t_ha=float("nan")), 2024)
    assert "N/A" in tab_map._build_tooltip(_row("MADA", Optical_Valid_Fraction=float("nan"), Last_NDVI=float("nan")), 2024)


def test_a_clicked_tooltip_names_its_granary_and_the_longest_matching_name_is_the_right_one():
    names = list(tab_map.GRANARY_META)
    for g in names:
        tip = tab_map._build_tooltip(_row(g), 2024)
        assert g in tip
        assert max((n for n in names if n in tip), key=len) == g, g          # the page matches a click by name, longest first, so KETARA / IADA KETARA are told apart


def test_the_screening_condition_rules():
    c = lambda **kw: tab_map._derive_condition(pd.Series(kw))
    assert c(Optical_Valid_Fraction=0.30, Recent_status="behind") == "Limited satellite visibility"      # too little clear sky beats everything else
    assert c(Optical_Valid_Fraction=0.90, Recent_status="behind") == "Inspect declining vegetation"
    assert c(Optical_Valid_Fraction=0.90, Recent_status="ahead") == "Maintain field surveillance"
    assert c(Optical_Valid_Fraction=0.90, Yield_z=-1.0) == "Inspect declining vegetation"
    assert c(Optical_Valid_Fraction=0.90, Yield_z=1.0) == "Maintain field surveillance"
    assert c(Optical_Valid_Fraction=0.90, Yield_z=0.0) == "Routine monitoring"
    assert c() == "Routine monitoring" and all(k in tab_map.CONDITION_META for k in ("Routine monitoring", "Limited satellite visibility"))


def test_the_fixed_legend_is_five_equal_bands_from_1_87_to_4_81():
    e = tab_map.FIXED_YIELD_EDGES
    assert e == [2.46, 3.04, 3.63, 4.22] and len(tab_map.YIELD_COLOURS) == len(e) + 1 == 5
    assert np.allclose(np.diff([1.87] + e + [4.81]), (4.81 - 1.87) / 5, atol=0.01)


def test_yield_and_ndvi_colour_classes_and_missing_is_grey():
    y, C = tab_map._yield_colour, tab_map.YIELD_COLOURS
    assert y(1.0) == C[0] and y(2.459) == C[0] and y(2.46) == C[1] and y(3.0) == C[1] and y(3.04) == C[2] and y(3.63) == C[3] and y(4.22) == C[4] and y(6.0) == C[4]
    n = tab_map._ndvi_colour
    # the map spec's group-sample NDVI bins
    assert (n(0.1), n(0.2), n(0.4), n(0.6), n(0.8), n(0.9)) == ("#CBD5E1", "#93C5FD", "#6EE7B7", "#16A34A", "#14532D", "#14532D")
    assert n(-0.1) == "#E2E8F0"
    for bad in (float("nan"), None):
        assert y(bad) == tab_map.NO_DATA_COLOUR and n(bad) == tab_map.NO_DATA_COLOUR


@needs_data
def test_page_1_shows_only_the_selected_granary_and_switching_refreshes_everything():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.session_state["nav_mode"] = "KPKM Programme Manager"
    at.session_state["kpkm_page_idx"] = 0
    at.run()
    assert not at.exception
    radio = next(r for r in at.radio if "Colour map by" in r.label)
    assert list(radio.options) == ["Reported Yield", "Annual Rainfall", "Mean Temperature",
                                   "Crop Greenness (EVI)", "Crop Greenness (NDVI)"]
    md = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    g = at.session_state["granary"]
    assert f"{g} · field map" in md                                                        # the map section is labelled with the granary
    assert any(m.label.startswith("Yield") and "kg/ha" in m.label for m in at.metric)     # short titles; the granary is in the banner
    assert "Suggested officer follow-up" in md and g in md
    for other in ("KADA", "MADA", "IADA Rompin"):                                        # switching refreshes the whole page
        at.session_state["granary"] = other
        at.run()
        assert not at.exception
        md = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
        assert f"{other} · field map" in md, other
        assert any(m.label.startswith("Yield") and "kg/ha" in m.label for m in at.metric), other
        assert any(m.label.startswith("Seasonal rainfall") for m in at.metric), other
        assert f"Suggested officer follow-up · {other}" in md, other
    next(b for b in at.selectbox if b.label == "Reference Year").select(2017).run()
    assert not at.exception                                                              # other years render too


@needs_data
def test_the_reference_practice_file_has_who_what_window_and_a_source_for_every_row():
    r = pd.read_csv(DATA / "advisory_reference_practice.csv")
    assert len(r) >= 3 and list(r.columns) == ["Who", "Topic", "Window", "What", "Source"] and r.notna().all().all()


def test_the_map_table_falls_back_to_the_yield_table_and_derives_the_optical_fraction(tmp_path):
    y = tmp_path / "y.csv"
    pd.DataFrame({"District": ["A", "B"], "Year": [2024, 2024], "Yield_kg_ha": [4000.0, 3500.0], "Optical_observed_pct": [50.0, 80.0]}).to_csv(y, index=False)
    d = tab_map._map_table(str(tmp_path / "missing_stage.csv"), str(y), 0.0)
    assert list(d.columns) == ["District", "Year", "Yield_kg_ha", "Optical_Valid_Fraction"] and d.Optical_Valid_Fraction.tolist() == [0.5, 0.8]


@needs_data
def test_the_map_table_prefers_the_growth_stage_table_and_has_81_granary_years():
    d = tab_map._map_table(str(STAGE), str(DATA / "transfer_yield_dataset.csv"), 0.0)
    assert len(d) == 81 and d.District.nunique() == 9 and sorted(d.Year.unique()) == list(range(2017, 2026))     # 9 granaries x 9 seasons
    assert d.Optical_Valid_Fraction.between(0, 1).all()
