"""The Page 1 granary map must draw the ORIGINAL geometries from the existing geo files (the source of truth,
per geo/README.txt): the granary's administrative-district outer boundary from geo/malaysia_districts.geojson and
its individual paddy-field parcels from geo/paddy_planmalaysia.geojson, associated by geo/granary_scheme_map.csv.
No simplification into rectangles, no substitute boundaries, no other data source.

Run: python -m pytest tests/test_geojson_parcels.py -q
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")

GEO = ROOT / "geo"
needs_geo = pytest.mark.skipif(not (GEO / "paddy_planmalaysia.geojson").exists(), reason="needs the geo folder")
DATA = ROOT / "data"
needs_data = pytest.mark.skipif(not (DATA / "transfer_stage_dataset.csv").exists(), reason="needs the project data")


def _ring(ring):
    return [list(pt) for pt in ring]


@needs_geo
def test_the_parcel_loader_keeps_the_exact_stored_geometries():
    from dashboard import adminmap
    pr = adminmap.load_parcels()
    assert pr is not None and len(pr) > 0
    with open(GEO / "paddy_planmalaysia.geojson", encoding="utf-8") as f:
        feats = json.load(f)["features"]
    # every loaded ring must appear verbatim in the geojson (same coordinate lists, in order)
    src_rings = set()
    for ft in feats:
        g = ft["geometry"]
        if g is None:
            continue
        for poly in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            for ring in poly:
                src_rings.add(json.dumps(ring))
    n_checked = 0
    for r in pr.itertuples():
        for ring in r.rings:
            assert json.dumps(ring) in src_rings, (r.District, r.parcel_id)
            n_checked += 1
        if n_checked > 500:                                     # spot-check 500+ rings: exactness, not just presence
            break
    assert n_checked > 0


@needs_geo
def test_parcels_belong_to_their_granary_and_only_that_granary():
    from dashboard import adminmap
    pr = adminmap.load_parcels()
    for g in ("MADA", "KADA", "KETARA", "IADA Kerian", "IADA Barat Laut Selangor"):
        sub = pr[pr.District == g]
        assert len(sub) > 0, g
        # scheme names match granary_scheme_map.csv exactly
        import pandas as pd
        sm = pd.read_csv(GEO / "granary_scheme_map.csv")
        expected = {str(s).strip() for s in sm[sm.Granary == g].Scheme}
        assert set(sub.scheme) <= expected | {"unnamed"} | {""}, (g, set(sub.scheme))
    # no parcel appears under two granaries
    assert not (pr.groupby("parcel_id").District.nunique() > 1).any()


@needs_geo
def test_granary_boundary_is_the_exact_stored_outer_ring():
    from dashboard import adminmap
    res = adminmap.load_granary_boundary("MADA")
    assert res is not None and res[0]
    rings, admin = res
    with open(GEO / "malaysia_districts.geojson", encoding="utf-8") as f:
        by_name = {ft["properties"]["name"]: ft for ft in json.load(f)["features"]}
    src_outer = {}
    for dist in ("Kota Setar", "Kubang Pasu", "Yan"):
        g = by_name[dist]["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        src_outer[dist] = [poly[0] for poly in polys]              # the stored OUTER rings
    for dist_name, ring in rings:
        assert ring in src_outer[dist_name], dist_name             # byte-identical to the stored outer ring
    assert "Kota Setar" in admin and "Kubang Pasu" in admin and "Yan" in admin


@needs_geo
@needs_data
def test_page_1_renders_both_layers_with_field_level_information():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["nav_mode"] = "KPKM Programme Manager"
    at.session_state["kpkm_page_idx"] = 0
    at.session_state["granary"] = "MADA"
    at.run()
    assert not at.exception
    # the caption states both layers and the PARCEL count (distinct GeoJSON features, not polygon parts),
    # with the total area summed once per feature (each parcel's recorded 'luhek' area counted exactly once)
    from dashboard import adminmap
    counts = adminmap.parcel_counts_by_granary()
    n, ha = int(counts.loc["MADA", "n_features"]), float(counts.loc["MADA", "area_ha"])
    md = " ".join(m.value for m in at.markdown) + " " + " ".join(c.value for c in at.caption)
    assert f"{n} individual paddy fields (PLANMalaysia parcels, original geometries" in md
    assert f"about {ha:,.0f} ha in total" in md
    assert "boundary (administrative districts, drawn exactly as stored)" in md
    assert "Hover a field for its details" in md
    assert n == 1627 and abs(ha - 81872.59) < 1.0            # the registry-verified MADA figures (137 for BLS is the same check)


@needs_geo
@needs_data
def test_the_rendered_polygon_coordinates_match_the_geojson_exactly():
    """The acceptance test: rebuild the map the page renders (capturing the folium object st_folium receives) and
    compare every Polygon's locations against the stored geojson rings ([lon, lat] -> folium [lat, lon])."""
    import folium
    from unittest.mock import patch
    from dashboard import adminmap
    from dashboard.data import load
    from dashboard import portfolio as P
    import dashboard.tab_map as tm

    captured = {}

    def fake_st_folium(m, **kw):
        captured["map"] = m
        return {"last_object_clicked_tooltip": ""}

    with patch("streamlit_folium.st_folium", side_effect=fake_st_folium):
        D = load()
        t = P.assess(D, P.ref_year(D))
        tm._granary_folium_map(D, t, P.ref_year(D), "KETARA", "Reported Yield")

    m = captured.get("map")
    assert m is not None
    polys = [ch for ch in m._children.values() if isinstance(ch, folium.Polygon)]
    assert len(polys) > 0

    # boundary: the EXACT stored outer rings of KETARA's district (Besut), converted to [lat, lon]
    rings, _admin = adminmap.load_granary_boundary("KETARA")
    boundary_rings = {json.dumps([[pt[1], pt[0]] for pt in ring]) for _d, ring in rings}
    # parcels: the exact stored rings of KETARA's paddy fields
    pr = adminmap.load_parcels()
    ket = pr[pr.District == "KETARA"]
    parcel_rings = {json.dumps([[pt[1], pt[0]] for pt in ring]) for r in ket.itertuples() for ring in r.rings}
    matched_boundary = matched_parcel = 0
    for p in polys:
        locs = json.dumps([list(x) for x in p.locations])
        if locs in boundary_rings:
            matched_boundary += 1
        elif locs in parcel_rings:
            matched_parcel += 1
        else:
            raise AssertionError(f"a rendered polygon matches no stored ring: {locs[:120]}")
    assert matched_boundary == len(boundary_rings), (matched_boundary, len(boundary_rings))
    # every stored parcel ring is drawn (outer rings filled, interior rings as outlines)
    assert matched_parcel == len(parcel_rings), (matched_parcel, len(parcel_rings))
