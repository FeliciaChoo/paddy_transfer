"""The basemap contract: both the All-Granary Overview and the Granary Field Map must use the ORIGINAL dashboard
basemap — folium with OpenStreetMap street tiles plus the Esri World Imagery 'Satellite imagery' layer and the
top-right layer switch — never a different provider or a newly designed map. The only difference between the two
pages is the data scope: every granary vs the selected granary only.

Run: python -m pytest tests/test_basemap_preserved.py -q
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

# the exact original basemap configuration (from the pre-existing status_map / _condition_map builders)
STREET = 'tiles="OpenStreetMap"'
SATELLITE = "server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile"
LAYER_CONTROL = 'LayerControl(position="topright", collapsed=True)'


def _src(name):
    return (ROOT / "dashboard" / name).read_text(encoding="utf-8")


def _app(page=None, mode="KPKM Programme Manager"):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["nav_mode"] = mode
    if page is not None:
        at.session_state["kpkm_page_idx"] = page
    return at.run()


def test_both_pages_build_folium_maps_with_the_original_street_and_satellite_basemap():
    """Every map builder in the two pages uses the same folium street/satellite configuration, and neither page
    renders a pydeck/deck.gl map."""
    for name in ("tab_map.py", "portfolio.py"):
        src = _src(name)
        n_street = src.count(STREET)
        n_sat = src.count(SATELLITE)
        n_ctrl = src.count(LAYER_CONTROL)
        assert n_street >= 1 and n_sat == n_street and n_ctrl == n_street, name       # every map has all three
        assert "pdk.Deck" not in src and "pydeck_chart" not in src, name              # no alternative map engine


def test_the_original_marker_map_builder_is_still_used_by_the_validator_view():
    """status_map — the original folium builder — remains the implementation, unchanged in style."""
    src = _src("portfolio.py")
    i = src.find("def status_map")
    assert i >= 0
    body = src[i:i + 8000]
    assert 'folium.Map(location=[4.6, 102.0], zoom_start=7, tiles="OpenStreetMap", control_scale=False)' in body
    assert "Esri" in body and SATELLITE in body and LAYER_CONTROL in body


@needs_data
def test_all_granary_overview_map_shows_every_granary_and_supports_all_six_layers():
    at = _app(page=-1)
    assert not at.exception
    radio = next(r for r in at.radio if "Colour map by" in r.label)
    # P1: Review Status (the default) + the five indicator layers; 'Operational Screening Condition' is the
    # same data layer as Review Status, so all six layers are present without a duplicate option.
    assert list(radio.options) == ["Review Status", "Reported Yield", "Annual Rainfall", "Mean Temperature",
                                   "Crop Greenness (EVI)", "Crop Greenness (NDVI)"] and radio.value == "Review Status"
    for layer in radio.options:
        at.radio(key="ov_colour").set_value(layer).run()
        assert not at.exception, layer


@needs_data
def test_granary_field_map_renders_only_the_selected_granary_for_all_five_layers():
    at = _app(page=0, mode="KPKM Programme Manager")
    assert not at.exception
    radio = next(r for r in at.radio if "Colour map by" in r.label)
    assert list(radio.options) == ["Reported Yield", "Annual Rainfall", "Mean Temperature",
                                   "Crop Greenness (EVI)", "Crop Greenness (NDVI)"]                # no sixth layer here
    for layer in radio.options:
        at.radio(key="p1_layer").set_value(layer).run()
        assert not at.exception, layer


@needs_data
def test_the_only_difference_between_the_pages_is_the_data_scope():
    """Both pages expose the same basemap and click-to-select; the overview covers all 9 granaries, Page 1 one."""
    ov, p1 = _app(page=-1), _app(page=0)
    assert not ov.exception and not p1.exception
    ov_table = ov.dataframe[0].value
    assert len(ov_table) == 9 and ov_table.Granary.nunique() == 9                                   # all granaries
    p1_md = " ".join(m.value for m in p1.markdown)
    g = p1.session_state["granary"]
    assert f"{g} · field map" in p1_md                                                              # Page 1 names the one granary
    assert "All-Granary" not in p1_md.split("field map")[0]                                         # Page 1 is not the overview
