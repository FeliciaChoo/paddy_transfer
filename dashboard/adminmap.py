"""Administrative shapes for the maps: each granary is drawn as the district(s) it covers, over a state base map.

Reads geo/malaysia_districts.geojson, geo/malaysia_states.geojson and geo/granary_districts.csv (see geo/README.txt).
If those files are missing everything returns None and the maps fall back to the sampled-pixel outlines.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

GEO = Path(__file__).resolve().parent.parent / "geo"
BORNEO = {"Sabah", "Sarawak", "WP Labuan"}                 # no granary there; leaving them out keeps the map light and focused
DISTRICT_EPS, STATE_EPS = 0.002, 0.006                    # simplification tolerance in degrees (~200 m / ~650 m)


def _rdp(pts, eps):
    """Douglas-Peucker line simplification (iterative, numpy)."""
    pts = np.asarray(pts, float)
    if len(pts) < 5:
        return pts
    keep = np.zeros(len(pts), bool)
    keep[[0, -1]] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = pts[a], pts[b]
        seg = q - p
        n = np.hypot(*seg)
        mid = pts[a + 1:b]
        dist = (np.hypot(*(mid - p).T) if n == 0 else np.abs(seg[0] * (mid[:, 1] - p[1]) - seg[1] * (mid[:, 0] - p[0])) / n)
        i = int(dist.argmax())
        if dist[i] > eps:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return pts[keep]


def _area_centroid(ring):
    r = np.asarray(ring, float)
    x, y = r[:, 0], r[:, 1]
    cr = x[:-1] * y[1:] - x[1:] * y[:-1]
    a = cr.sum() / 2
    if abs(a) < 1e-12:
        return abs(a), r.mean(0)
    return abs(a), np.array([((x[:-1] + x[1:]) * cr).sum() / (6 * a), ((y[:-1] + y[1:]) * cr).sum() / (6 * a)])


def _polys(geom, eps):
    """GeoJSON Polygon/MultiPolygon -> list of polygons, each a list of rings [[lon, lat], ...] (holes kept)."""
    parts = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    out = []
    for poly in parts:
        rings = []
        for k, ring in enumerate(poly):
            s = _rdp(ring, eps)
            if len(s) >= 4 and (k == 0 or _area_centroid(s)[0] > 1e-6):
                rings.append(np.round(s, 4).tolist())
        if rings and _area_centroid(rings[0])[0] > 2e-6:         # drop specks smaller than ~0.03 km2
            out.append(rings)
    return out


@st.cache_data(show_spinner=False)
def load():
    """(granary_parts, granary_points, state_base) as DataFrames, or None when the geo files are not there."""
    try:
        dist = json.load(open(GEO / "malaysia_districts.geojson", encoding="utf-8"))
        stat = json.load(open(GEO / "malaysia_states.geojson", encoding="utf-8"))
        mp = pd.read_csv(GEO / "granary_districts.csv")
    except (OSError, ValueError):
        return None
    by_name = {f["properties"]["name"]: f for f in dist["features"]}
    parts, pts = [], []
    for g, sub in mp.groupby("Granary", sort=False):
        found = [r for r in sub.itertuples() if r.District in by_name]
        if not found:
            continue
        allp, wsum, c = [], 0.0, np.zeros(2)
        for r in found:
            for poly in _polys(by_name[r.District]["geometry"], DISTRICT_EPS):
                allp.append(poly)
                a, cc = _area_centroid(poly[0])
                wsum += a
                c += a * cc
        admin = ", ".join(r.District for r in found) + " (" + ", ".join(sorted(set(sub.State))) + ")"
        for poly in allp:
            parts.append(dict(District=g, polygon=poly, Admin=admin))
        pts.append(dict(District=g, Longitude=c[0] / wsum, Latitude=c[1] / wsum, Admin=admin))
    base = []
    for f in stat["features"]:
        nm = f["properties"].get("name")
        if nm in BORNEO:
            continue
        for poly in _polys(f["geometry"], STATE_EPS):
            base.append(dict(State=nm, polygon=poly))
    return pd.DataFrame(parts), pd.DataFrame(pts), pd.DataFrame(base)


def peninsula_view():
    """(lat, lon, zoom) that frames the whole of Peninsular Malaysia."""
    return 4.1, 102.1, 5.6


def bounds_of(granary=None):
    """(lon0, lat0, lon1, lat1) of one granary's shapes, or of all of them; None when there are no admin shapes"""
    g = load()
    if g is None or g[0].empty:
        return None
    p = g[0] if granary is None else g[0][g[0].District == granary]
    if p.empty:
        return None
    xy = np.array([pt for poly in p.polygon for pt in poly[0]])
    return (*xy.min(0), *xy.max(0))


# ----------------------------------------------------------------------------------------------------------------------
# individual paddy-field parcels (geo/paddy_planmalaysia.geojson, associated to granaries by geo/granary_scheme_map.csv)
# The ORIGINAL parcel geometries are kept exactly as stored (no simplification): the acceptance test compares the
# rendered polygons against the stored coordinates. See geo/README.txt for the fields and provenance.
@st.cache_data(show_spinner=False)
def load_parcels():
    """DataFrame with one row per polygon part of a paddy-field parcel feature: District (granary), scheme, state,
    area_ha (the FEATURE-level 'luhek' attribute, repeated on each part of that feature — sum it only once per
    feature_id), feature_id (the source GeoJSON feature), rings (the polygon's rings exactly as stored in the
    GeoJSON, [lon, lat]), centroid. None when the geo files are missing."""
    try:
        paddy = json.load(open(GEO / "paddy_planmalaysia.geojson", encoding="utf-8"))
        sm = pd.read_csv(GEO / "granary_scheme_map.csv")
    except (OSError, ValueError):
        return None
    schemes = {str(r.Scheme).strip(): str(r.Granary).strip() for r in sm.itertuples()}
    unnamed = {str(r.Granary).strip() for r in sm.itertuples() if str(r.Scheme).strip() == "unnamed"}
    rows = []
    for fi, f in enumerate(paddy["features"]):
        props = f["properties"] or {}
        nm = str(props.get("nmskim") or "").strip()
        granary = schemes.get(nm)
        if granary is None and nm == "" and str(props.get("negeri")) == "Pahang" and str(props.get("jelapang")) == "Dalam":
            # the 13 unnamed Pahang parcels are shared by the granaries mapped to 'unnamed' (see geo/README.txt)
            hits = {schemes.get("unnamed"), *unnamed} - {None}
            granary = None if len(hits) > 1 else next(iter(hits), None)
        if granary is None:
            continue
        geom = f["geometry"]
        if geom is None:
            continue
        parts = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for i, poly in enumerate(parts):
            rings = [list(ring) for ring in poly]                       # exact stored coordinates, unmodified
            xs = [pt[0] for ring in rings for pt in ring]
            ys = [pt[1] for ring in rings for pt in ring]
            # feature_id identifies the source GeoJSON feature: 'luhek' (area_ha) is a FEATURE attribute, so it must
            # only ever be summed once per feature_id, never once per polygon part (which double-counts the area).
            rows.append(dict(District=granary, scheme=nm or "unnamed", state=str(props.get("negeri") or ""),
                             area_ha=float(props.get("luhek")) if props.get("luhek") is not None else np.nan,
                             feature_id=fi, parcel_id=f"{granary}#{len(rows)}", part=i, rings=rings,
                             Longitude=float(np.mean(xs)), Latitude=float(np.mean(ys))))
    return pd.DataFrame(rows) if rows else None


@st.cache_data(show_spinner=False)
def parcel_counts_by_granary():
    """(n_features, area_ha) per granary, each counted ONCE per source GeoJSON feature: distinct feature_ids and
    the 'luhek' area summed once per feature. This is the source of truth for parcel counts and total paddy area;
    len(load_parcels()) counts polygon PARTS, not parcels. None when the geo files are missing."""
    pr = load_parcels()
    if pr is None:
        return None
    one = pr.drop_duplicates("feature_id")
    return one.groupby("District").agg(n_features=("feature_id", "count"), area_ha=("area_ha", "sum"))


@st.cache_data(show_spinner=False)
def load_granary_boundary(granary: str):
    """The granary's boundary EXACTLY as stored in geo/malaysia_districts.geojson: list of outer rings, each a list
    of [lon, lat] points, unmodified (no simplification, no rounding). None when the geo files are missing."""
    try:
        dist = json.load(open(GEO / "malaysia_districts.geojson", encoding="utf-8"))
        mp = pd.read_csv(GEO / "granary_districts.csv")
    except (OSError, ValueError):
        return None
    by_name = {f["properties"]["name"]: f for f in dist["features"]}
    rows = mp[mp.Granary == granary]
    if rows.empty:
        return None
    rings = []
    admin = ", ".join(r.District for r in rows.itertuples())
    for r in rows.itertuples():
        f = by_name.get(r.District)
        if f is None:
            continue
        g = f["geometry"]
        for poly in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            rings.append((r.District, poly[0]))                 # the OUTER ring, exactly as stored
    return rings if rings else None, admin
