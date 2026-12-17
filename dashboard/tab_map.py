import html as _h
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import folium
from branca.element import MacroElement, Template
from streamlit_folium import st_folium

CONDITION_META = {
    "Inspect declining vegetation": {
        "color": "#DC2626",
        "expected": "NDVI dropped below forecast range in recent decades",
        "action": "Inspect field bunds, pest incidence, and water stress before next fertilizing round.",
    },
    "Limited satellite visibility": {
        "color": "#8B95A5",
        "expected": "Insufficient / cloud-obscured optical data (< 45% valid coverage)",
        "action": "An assigned drain/bund clearance list and a revised weather-sensitive work roster.",
    },
    "Confirm establishment": {
        "color": "#EAB308",
        "expected": "Early vegetative / transplanting window (0–30 HST)",
        "action": "Verify uniform crop establishment, seedling survival, and early water level (3–5 cm).",
    },
    "Review harvest progress": {
        "color": "#7E22CE",
        "expected": "Late ripening / maturity stage (> 85 HST)",
        "action": "Drain fields 10–14 days pre-harvest and schedule combine harvester logistics.",
    },
    "Maintain field surveillance": {
        "color": "#0E7490",
        "expected": "Reproductive / heading transition (40–70 HST)",
        "action": "Maintain 5–10 cm standing water depth and weekly IPM pest scouting.",
    },
    "Routine monitoring": {
        "color": "#15803D",
        "expected": "Canopy greenness tracking within normal seasonal band",
        "action": "Continue routine irrigation schedule and standard NPK/Urea split application.",
    },
}

# Status tiers shown in the summary strip above the map (the CTS screening rules, stated in one line each).
STATUS_TIERS = [
    ("review", "▲ Priority review", "Yield_z <= -0.75 OR Recent_status == 'behind'"),
    ("data", "◇ Data to verify", "Optical_Valid_Fraction < 0.45 OR Jump >= 20% (R08) OR Shared series (R09) OR Recent_status == 'ahead' (R03) OR missing yield"),
    ("routine", "✔ Routine monitoring", "Default when no review/data flag triggers"),
]

# NDVI fill colours for the map (group sample NDVI index), used when 'Colour fields by' = NDVI.
NDVI_BINS = [("#E2E8F0", "Below 0"), ("#CBD5E1", "0–0.2"), ("#93C5FD", "0.2–0.4"), ("#6EE7B7", "0.4–0.6"), ("#16A34A", "0.6–0.8"), ("#14532D", "0.8–1.0")]

# Stage bands for the register's action basis (HST = days after sowing). Stage is derived from the planting calendar
# / phenology green-up, never from the satellite 'ahead'/'behind' anomaly.
STAGE_BANDS = [
    ("0–30 HST", "Vegetative / establishment", "Confirm establishment", "Verify uniform crop establishment, seedling survival, and early water level (3–5 cm)."),
    ("40–70 HST", "Reproductive / heading transition", "Maintain field surveillance", "Maintain 5–10 cm standing water depth and weekly IPM pest scouting."),
    ("> 85 HST", "Late ripening / maturity", "Review harvest progress", "Drain fields 10–14 days pre-harvest and schedule combine harvester logistics."),
]
STAGE_SOURCE = "KPKM Staggered Paddy Planting Schedule & DOA Manual Tanaman Padi"
NDVI_STALE_DAYS = 45          # a single-day snapshot older than this falls back to the latest clear-sky decade

YIELD_COLOURS = ["#DC2626", "#F59E0B", "#FEF08A", "#86EFAC", "#15803D"]
FIXED_YIELD_EDGES = [2.46, 3.04, 3.63, 4.22]
NO_DATA_COLOUR = "#8B95A5"

GRANARY_META = {
    "MADA": {"coords": [6.12, 100.37], "state": "Kedah & Perlis", "s1": "Mar – Jul", "s2": "Sep – Jan"},
    "IADA Pulau Pinang": {"coords": [5.42, 100.43], "state": "Pulau Pinang", "s1": "Apr – Aug", "s2": "Oct – Feb"},
    "IADA Kerian": {"coords": [5.01, 100.48], "state": "Perak", "s1": "Mar – Jul", "s2": "Sep – Jan"},
    "IADA Seberang Perak": {"coords": [4.10, 100.95], "state": "Perak", "s1": "Mar – Jul", "s2": "Sep – Jan"},
    "IADA Barat Laut Selangor": {"coords": [3.55, 101.10], "state": "Selangor", "s1": "Jan – Apr (4 Blocks)", "s2": "Jul – Oct (4 Blocks)"},
    "KADA": {"coords": [6.05, 102.28], "state": "Kelantan", "s1": "May – Sep", "s2": "Nov – Mar"},
    "IADA Kemasin Semerak": {"coords": [5.95, 102.42], "state": "Kelantan", "s1": "May – Sep", "s2": "Nov – Mar"},
    "KETARA": {"coords": [5.68, 102.62], "state": "Terengganu", "s1": "May – Sep", "s2": "Nov – Mar"},
    "IADA KETARA": {"coords": [5.68, 102.62], "state": "Terengganu", "s1": "May – Sep", "s2": "Nov – Mar"},
    "IADA Pekan": {"coords": [3.50, 103.38], "state": "Pahang", "s1": "Apr – Aug", "s2": "Oct – Feb"},
    "IADA Rompin": {"coords": [2.80, 103.48], "state": "Pahang", "s1": "Apr – Aug", "s2": "Oct – Feb"},
}


def _derive_condition(row) -> str:
    ovf = row.get("Optical_Valid_Fraction", np.nan)
    if pd.notna(ovf) and ovf < 0.45:
        return "Limited satellite visibility"

    status = str(row.get("Recent_status", "")).strip().lower()
    if status == "behind":
        return "Inspect declining vegetation"
    if status == "ahead":
        return "Maintain field surveillance"

    yz = row.get("Yield_z", np.nan)
    if pd.notna(yz):
        if yz < -0.75:
            return "Inspect declining vegetation"
        if yz > 0.75:
            return "Maintain field surveillance"
    return "Routine monitoring"


def _yield_colour(val: float) -> str:
    if pd.isna(val):
        return NO_DATA_COLOUR
    for edge, col in zip(FIXED_YIELD_EDGES, YIELD_COLOURS):
        if val < edge:
            return col
    return YIELD_COLOURS[-1]


def _ndvi_colour(val: float) -> str:
    if pd.isna(val):
        return NO_DATA_COLOUR
    if val < 0:
        return "#E2E8F0"
    if val < 0.2:
        return "#CBD5E1"
    if val < 0.4:
        return "#93C5FD"
    if val < 0.6:
        return "#6EE7B7"
    if val < 0.8:
        return "#16A34A"
    return "#14532D"


@st.cache_data(show_spinner=False)
def _latest_ndvi_by_field(series_path: str, mtime: float) -> pd.DataFrame:
    """Latest clear-sky decade reading per field from ndvi_district_decade.csv: District, Date, NDVI."""
    p = Path(series_path)
    if not p.exists():
        return pd.DataFrame(columns=["District", "Date", "NDVI"])
    d = pd.read_csv(p, usecols=["District", "Date", "NDVI"])
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    d = d.dropna(subset=["Date", "NDVI"]).sort_values("Date")
    return d.groupby("District", as_index=False).tail(1)[["District", "Date", "NDVI"]]


def _field_ndvi(D, snapshot_ndvi: pd.Series, snapshot_date, series_last: pd.DataFrame):
    """NDVI to colour a field by: the single-day snapshot while it is fresh, else the latest clear-sky decade.

    Returns (value, label) where label says which source the value came from (never invented)."""
    today = pd.Timestamp.today().normalize()
    out = {}
    last_dec = series_last.set_index("District") if len(series_last) else pd.DataFrame()
    snap_fresh = pd.notna(snapshot_date) and (today - pd.Timestamp(snapshot_date)).days <= NDVI_STALE_DAYS
    for g in snapshot_ndvi.index:
        snap = snapshot_ndvi.get(g, np.nan)
        if snap_fresh and pd.notna(snap):
            out[g] = (float(snap), f"snapshot {pd.Timestamp(snapshot_date).date()}")
        elif g in last_dec.index:
            r = last_dec.loc[g]
            out[g] = (float(r.NDVI), f"latest clear-sky decade {r.Date.date()}")
        else:
            out[g] = (np.nan, "no NDVI on file")
    return out


def _stage_hst(D, g) -> tuple:
    """(HST estimate, stage band) from the detected green-up decade of the current cycle vs the latest NDVI decade.

    The stage comes from the planting calendar / phenology green-up, never from the 'ahead'/'behind' satellite anomaly.
    Beyond ~120 HST the crop cycle is over, so no stage is claimed."""
    try:
        gu = pd.read_csv(D.DATA_DIR / "phenology_greenup.csv")
    except (FileNotFoundError, OSError):
        return None, None
    gu = gu[gu.District == g].sort_values("Year")
    if gu.empty:
        return None, None
    last_year = int(gu.Year.iloc[-1])
    r = gu.iloc[-1]
    greenups = [d for d in (r.C1_Greenup_Decade, r.C2_Greenup_Decade) if pd.notna(d)]
    if not greenups:
        return None, None
    series = getattr(D, "series", None)
    last_dec = int(series[series.District == g].Decade_N.max()) if series is not None and (series.District == g).any() else 36
    hst = (last_dec - int(max(greenups))) * 10
    if hst < 0 or hst > 120:
        return hst, None                                                                  # between cycles / fallow: no stage claimed
    for band, stage, _cond, _action in STAGE_BANDS:
        lo, hi = (0, 30) if band == "0–30 HST" else ((40, 70) if band == "40–70 HST" else (85, 120))
        if lo <= hst <= hi:
            return hst, (band, stage, _cond, _action)
    return hst, None                                                                      # gap between bands (31–39, 71–84 HST)


def _status_summary_strip(t_year):
    """The three status tiers with their live counts, above the map (replacing the tiny glyphs inside the markers)."""
    counts = t_year.Level.value_counts()
    cols = st.columns(3)
    for col, (code, label, rule) in zip(cols, STATUS_TIERS):
        n = int(counts.get(code, 0))
        icon = {"review": "▲", "data": "◇", "routine": "✔"}[code]
        colour = {"review": "#D97706", "data": "#6B7280", "routine": "#15803D"}[code]
        col.metric(label, n, help=f"{rule}. Count of granaries at this status in the reference year. Status is assigned by CTS rules, not selected by you.")
        col.markdown(f'<span style="color:{colour};font-weight:700;">{icon}</span> '
                     f'<span style="font-size:12.5px;color:#43544B;">granar{"y" if n == 1 else "ies"} in the reference year</span>',
                     unsafe_allow_html=True)


def _build_tooltip(r, year: int) -> str:
    t_ha_txt = f"{r['Yield_t_ha']:.2f} t/ha ({r['Yield_kg_ha']:,.0f} kg/ha)" if pd.notna(r["Yield_t_ha"]) else "No reference"
    ovf_txt = f"{100 * r['Optical_Valid_Fraction']:.1f}%" if pd.notna(r["Optical_Valid_Fraction"]) else "N/A"
    ndvi_txt = f"{r['Last_NDVI']:.2f}" if pd.notna(r.get("Last_NDVI", np.nan)) else "N/A"
    return (
        f'<div style="font-family:Inter,sans-serif;font-size:13px;color:#0B2117;min-width:225px;">'
        f'<div style="font-weight:700;font-size:14px;color:#15803D;margin-bottom:4px;">'
        f'{_h.escape(str(r["District"]))} ({_h.escape(str(r["State"]))})</div>'
        f'<div><b>Screening Condition:</b> {_h.escape(str(r["Condition"]))}</div>'
        f'<div><b>Annual Yield ({year}):</b> {t_ha_txt}</div>'
        f'<div><b>Last NDVI / Optical Valid:</b> {ndvi_txt} / {ovf_txt}</div>'
        f'<div><b>Planting Windows:</b> S1 {_h.escape(str(r["Season_1_Window"]))} | S2 {_h.escape(str(r["Season_2_Window"]))}</div>'
        f'<div style="margin-top:4px;font-size:11px;color:#475569;">Click field for register details</div>'
        f"</div>"
    )


def _condition_map(D, t_year, ndvi_vals, selected=None, colour_mode="Condition", height=520):
    """Folium map of clean circular dots (no glyphs inside): fill = Condition or NDVI; the status tiers are in the strip above the map."""
    import folium
    from streamlit_folium import st_folium

    m = folium.Map(location=[4.6, 102.0], zoom_start=7, tiles="OpenStreetMap", control_scale=False)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", attr="Tiles &copy; Esri",
                     name="Satellite imagery", overlay=False, control=True).add_to(m)
    for r in t_year.itertuples():
        if colour_mode == "Condition":
            fill = CONDITION_META[_derive_condition({"Optical_Valid_Fraction": r.Optical, "Recent_status": r.Crop, "Yield_z": r.Yield_z})]["color"]
        else:
            fill = _ndvi_colour(ndvi_vals.get(r.Granary, (np.nan, ""))[0])
        ring = "box-shadow:0 0 0 4px #0B2117;" if r.Granary == selected else ""
        icon = folium.DivIcon(icon_size=(18, 18), icon_anchor=(9, 9), html=(
            f'<div style="width:18px;height:18px;border-radius:50%;background:{fill};border:2px solid #FFFFFF;{ring}"></div>'))
        yt = "not reported" if pd.isna(r.Yield) else f"{r.Yield:,.0f} kg/ha"
        nd = ndvi_vals.get(r.Granary, (np.nan, ""))
        nd_txt = f"{nd[0]:.2f} ({nd[1]})" if pd.notna(nd[0]) else "N/A"
        tip = (f'<div style="font-family:sans-serif;font-size:13px;min-width:215px;"><b>{_h.escape(r.Granary)}</b> ({_h.escape(r.State)})<br>'
               f'<b>{_h.escape(str(r.Year))} annual yield:</b> {yt}<br>'
               f'<b>NDVI:</b> {_h.escape(nd_txt)} · <b>Optical valid:</b> {"N/A" if pd.isna(r.Optical) else f"{r.Optical:.0%}"}<br>'
               f'<i>Hover for annual yield. Click a field for details.</i></div>')
        folium.Marker([r.Lat, r.Lon], icon=icon, tooltip=folium.Tooltip(tip, sticky=True)).add_to(m)
    pts = [[r.Lat, r.Lon] for r in t_year.itertuples()]
    if pts:
        m.fit_bounds(pts, padding=(40, 40), max_zoom=9)

    if colour_mode == "Condition":
        title = "Operational screening condition"
        items = [(meta["color"], label) for label, meta in CONDITION_META.items()]
    else:
        title = "Group sample NDVI (index)"
        items = [(c, rng) for c, rng in NDVI_BINS] + [(NO_DATA_COLOUR, "Insufficient / stale sample data")]
    rows_ = "".join(f'<div style="margin-bottom:3px;"><span style="background:{c};width:12px;height:12px;display:inline-block;margin-right:7px;border-radius:50%;vertical-align:middle;border:1px solid #fff;"></span>{_h.escape(l)}</div>' for c, l in items)
    leg = MacroElement()
    leg._template = Template("{% macro html(this, kwargs) %}"
                             '<div style="position:fixed;bottom:22px;left:22px;z-index:9999;background:rgba(255,255,255,.97);border:1px solid #DCE3D3;border-radius:10px;'
                             'padding:10px 14px;font-family:sans-serif;font-size:12px;color:#0B2117;box-shadow:0 4px 14px rgba(0,0,0,.12);">'
                             f'<div style="font-weight:700;margin-bottom:5px;">{_h.escape(title)}</div>{rows_}</div>{{% endmacro %}}')
    m.get_root().add_child(leg)
    folium.LayerControl(position="topright", collapsed=True).add_to(m)
    state = st_folium(m, key=f"condmap_{colour_mode}_{height}", use_container_width=True, height=height, returned_objects=["last_object_clicked_tooltip"])
    tip = str((state or {}).get("last_object_clicked_tooltip") or "")
    hit = next((n for n in sorted(t_year.Granary, key=len, reverse=True) if n in tip), None) if tip else None
    return hit


GRANARY_LAYERS = ["Reported Yield", "Seasonal Rainfall", "Mean Temperature", "Crop Greenness (EVI)", "Crop Greenness (NDVI)"]
_LAYER_COL = {"Reported Yield": "Yield_kg_ha", "Seasonal Rainfall": "Rain_mm", "Mean Temperature": "Mean_Temp_C",
              "Crop Greenness (EVI)": "EVI_mean", "Crop Greenness (NDVI)": "NDVI_mean"}
_LAYER_UNIT = {"Reported Yield": " kg/ha", "Seasonal Rainfall": " mm", "Mean Temperature": " °C", "Crop Greenness (EVI)": "", "Crop Greenness (NDVI)": ""}
_LAYER_FMT = {"Reported Yield": "{:,.0f}", "Seasonal Rainfall": "{:,.0f}", "Mean Temperature": "{:.1f}", "Crop Greenness (EVI)": "{:.2f}", "Crop Greenness (NDVI)": "{:.2f}"}


def _granary_history(D, g):
    """The selected granary's own year-by-year indicator history from the panel (missing stays missing)."""
    from .tab_overview import _panel_indicators
    panel = _panel_indicators()
    if panel is None:
        return None
    h = panel[panel.District == g].sort_values("Year").set_index("Year")
    return h[["Yield_kg_ha", "Rain_mm", "Mean_Temp_C", "EVI_mean", "NDVI_mean"]] if len(h) else None


def _granary_indicator_chart(D, g, layer):
    """One line: the selected granary's own history of the chosen indicator, with its own average as a dotted line."""
    h = _granary_history(D, g)
    if h is None:
        return None
    col = _LAYER_COL[layer]
    s = h[col].dropna()
    if len(s) < 2:
        return None
    fig = go.Figure()
    fig.add_scatter(x=s.index, y=s.values, mode="lines+markers", name=f"{g}: {layer}",
                    line=dict(color="#15803D", width=3), marker=dict(size=7))
    fig.add_hline(y=float(s.mean()), line_dash="dot", line_color="#475569", annotation_text=f"{g} average ({_LAYER_FMT[layer].format(s.mean())}{_LAYER_UNIT[layer]})",
                  annotation_position="bottom left")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=f"{layer}{_LAYER_UNIT[layer]}",
                      xaxis=dict(dtick=1), showlegend=False, plot_bgcolor="#FFFFFF")
    return fig


def _granary_folium_map(D, t_year, year, g, layer, height=440):
    """The selected granary ONLY, on the same folium street/satellite basemap as the rest of the dashboard
    (OpenStreetMap + Esri World Imagery, layer switch). Two layers from the existing geo files (geo/README.txt):

    - the granary's boundary: the OUTER outline of its administrative district(s) (geo/malaysia_districts.geojson,
      via granary_districts.csv), drawn unfilled with a bold outline;
    - the granary's individual paddy-field parcels (geo/paddy_planmalaysia.geojson, via granary_scheme_map.csv),
      drawn with their ORIGINAL stored geometries, each hoverable with its own field details.

    Returns the clicked granary if a granary-level element was clicked (parcels identify their granary)."""
    import folium
    from branca.element import MacroElement, Template
    from streamlit_folium import st_folium
    from . import adminmap, portfolio as P

    frame, spec = P.indicator_frame(D, t_year, year, layer)
    frame = frame[frame.District == g]
    col = spec["col"]
    safe = "_val"
    frame = frame.assign(_val=frame[col])
    val = frame["_val"].iloc[0] if len(frame) else np.nan
    fmt, unit = spec.get("fmt", "{}"), spec.get("unit", "")
    shown = "no value" if pd.isna(val) else fmt.format(val) + unit

    m = folium.Map(location=[4.6, 102.0], zoom_start=9, tiles="OpenStreetMap", control_scale=False)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", attr="Tiles &copy; Esri",
                     name="Satellite imagery", overlay=False, control=True).add_to(m)

    # ---- layer 1: the granary's boundary (administrative district outer outlines), EXACTLY as stored in the geojson
    adm = adminmap.load()
    b = None
    exact_b = adminmap.load_granary_boundary(g)
    if exact_b is not None and exact_b[0]:
        rings, admin_label = exact_b
        for dist_name, ring in rings:                          # ring is [lon, lat]; folium takes [lat, lon]
            pts = [(pt[1], pt[0]) for pt in ring]
            folium.Polygon(pts, fill=False, color="#0B2117", weight=3,
                           tooltip=f"<b>{_h.escape(g)}</b> · boundary: {_h.escape(dist_name)} (district) · {_h.escape(admin_label)}").add_to(m)
        xs = [pt[0] for _d, ring in rings for pt in ring]
        ys = [pt[1] for _d, ring in rings for pt in ring]
        b = (min(xs), min(ys), max(xs), max(ys))
    if adm is not None and not adm[0].empty:
        _parts, pts_df, _base = adm
        c = pts_df[pts_df.District == g]
        if len(c):
            c = c.iloc[0]
            folium.Marker([float(c.Latitude), float(c.Longitude)],
                          icon=folium.DivIcon(icon_size=(12, 12), icon_anchor=(6, 6), html=(
                              f'<div style="width:12px;height:12px;border-radius:50%;background:#15803D;border:2px solid #FFFFFF;box-shadow:0 0 0 4px #0B2117;"></div>')),
                          tooltip=folium.Tooltip(f'<div style="font-family:sans-serif;font-size:13px;"><b>{_h.escape(g)}</b><br>'
                                                 f'{_h.escape(layer)} {year}: <b>{_h.escape(shown)}</b><br><i>Click to select</i></div>', sticky=True)).add_to(m)
        if b is None:
            b = adminmap.bounds_of(g)

    # ---- layer 2: the granary's individual paddy-field parcels, original stored geometries, field-level hover
    parcels = adminmap.load_parcels()
    parcels = parcels[parcels.District == g] if parcels is not None else None
    n_fields = len(parcels) if parcels is not None else 0
    if n_fields:
        for pr in parcels.itertuples():
            for k, ring in enumerate(pr.rings):                    # holes drawn with the stored interior rings
                pts = [(pt[1], pt[0]) for pt in ring]
                if k == 0:
                    folium.Polygon(pts, fill=True, fill_color="#9DB387", fill_opacity=0.55, color="#769D18", weight=1,
                                   tooltip=folium.Tooltip(
                                       f'<div style="font-family:sans-serif;font-size:12px;"><b>Paddy field</b> · {_h.escape(g)}<br>'
                                       f'Scheme: {_h.escape(pr.scheme)}<br>'
                                       + (f'Area: {pr.area_ha:,.2f} ha<br>' if pd.notna(pr.area_ha) else '')
                                       + f'Field ID: {_h.escape(pr.parcel_id)}<br>'
                                       + f'<i>Part {pr.part + 1} of this field</i></div>', sticky=False)).add_to(m)
                else:
                    folium.Polygon(pts, fill=True, fill_color="#FFFFFF", fill_opacity=0.0, color="#769D18", weight=1,
                                   tooltip=None).add_to(m)
        # zoom to the parcels themselves when they are the tighter, more precise footprint
        if b is not None:
            lon0, lat0, lon1, lat1 = b
            pb = [[float(parcels.Latitude.min()), float(parcels.Longitude.min())],
                  [float(parcels.Latitude.max()), float(parcels.Longitude.max())]]
            if (lon1 - lon0) * (lat1 - lat0) > (pb[1][1] - pb[0][1]) * (pb[1][0] - pb[0][0]) * 25:
                m.fit_bounds(pb, padding=(40, 40))
            else:
                m.fit_bounds([[lat0, lon0], [lat1, lon1]], padding=(40, 40))
        else:
            m.fit_bounds([[float(parcels.Latitude.min()), float(parcels.Longitude.min())],
                          [float(parcels.Latitude.max()), float(parcels.Longitude.max())]], padding=(40, 40))
    elif b is not None:
        lon0, lat0, lon1, lat1 = b
        m.fit_bounds([[lat0, lon0], [lat1, lon1]], padding=(40, 40))
    if (parcels is None or n_fields == 0) and adm is None and len(D.fp[D.fp.District == g]):
        # no geo files at all: the previous sampled-pixel fallback, so the page still shows something
        for p in D.fp[D.fp.District == g].polygon:
            folium.Polygon([(pt[1], pt[0]) for pt in p], fill=True, fill_color="#9DB387", fill_opacity=0.55,
                           color="#769D18", weight=2, tooltip=f"{g} · sampled paddy pixels (geo files missing)").add_to(m)

    # ---- legend
    leg = MacroElement()
    fields_txt = f"{n_fields} individual paddy fields (PLANMalaysia)" if n_fields else "no paddy-field parcels on file for this granary"
    leg._template = Template("{% macro html(this, kwargs) %}"
                             '<div style="position:fixed;bottom:22px;left:22px;z-index:9999;background:rgba(255,255,255,.97);border:1px solid #DCE3D3;border-radius:10px;'
                             'padding:10px 14px;font-family:sans-serif;font-size:12px;color:#0B2117;box-shadow:0 4px 14px rgba(0,0,0,.12);">'
                             f'<div style="font-weight:700;margin-bottom:5px;">{_h.escape(g)} · {year}</div>'
                             f'<div style="margin-bottom:3px;">{fields_txt}</div>'
                             f'<div><span style="border:3px solid #0B2117;width:12px;height:12px;display:inline-block;margin-right:7px;vertical-align:middle;"></span>granary boundary (administrative districts)</div>'
                             f'<div><span style="background:#9DB387;width:12px;height:12px;display:inline-block;margin-right:7px;border:1px solid #769D18;vertical-align:middle;"></span>individual paddy field</div>'
                             f'<div style="margin-top:3px;">{ _h.escape(layer)} {year}: <b>{ _h.escape(shown)}</b></div>'
                             '</div>{% endmacro %}')
    m.get_root().add_child(leg)
    folium.LayerControl(position="topright", collapsed=True).add_to(m)

    state = st_folium(m, key=f"p1_map_{g}_{layer}_{year}", use_container_width=True, height=height, returned_objects=["last_object_clicked_tooltip"])
    tip = str((state or {}).get("last_object_clicked_tooltip") or "")
    return next((n for n in sorted(t_year.Granary, key=len, reverse=True) if n in tip), None) if tip else None


def render_leaflet_map(D=None, role="kpkm", title="Paddy field condition map"):
    """Page 1 · Granary Field Map: investigate ONE selected granary in detail.

    Manager view: only the selected granary is mapped (five indicator layers), KPI cards and history charts are its own,
    and any national number appears only as a clearly labelled comparison. Validator view (Step 1) keeps the national
    coverage map it needs for its data-quality audit."""
    from . import adminmap, explain, portfolio as P
    from .ui import apply_map_click

    if role == "validator":
        explain.page_header(title, "Check that every granary has enough satellite and yield data before any model is trusted.")
        _validator_coverage_map(D)
        return

    P.render_granary_banner(D, "Pages 1–4 all follow this granary")
    explain.page_header(title, f"A detailed look at ONE granary — {st.session_state.get('granary', '')}. Its map, yield history and weather/greenness indicators, with national figures shown only as labelled comparisons.")
    explain.wwsn(
        what=f"Everything on this page is specific to the selected granary: the map shows only its fields, the cards and charts show its own yield, rainfall, temperature, EVI and NDVI history.",
        why="A granary investigation needs its own evidence, not national averages presented as its results.",
        so_what="National values appear only where they are labelled 'national comparison'. Missing values are shown as missing, never zero.",
        next_="Colour the map by an indicator, read the cards and history charts, then move to Pages 2–4 for forecast accuracy and actions.")

    year = P.year_picker(D, st, label="Reference Year", key="map_year_w")
    g = st.session_state.get("granary")
    t_year = P.assess(D, year)

    # ---- the granary's own KPI cards (selected-granary values; national only as labelled comparisons)
    r = t_year[t_year.Granary == g].iloc[0]
    panel_h = _granary_history(D, g)
    nat_yield = float(D.MEAN_YIELD.mean()) if len(D.MEAN_YIELD) else np.nan
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"{g} · Yield {year}", "not reported" if pd.isna(r.Yield) else f"{r.Yield:,.0f} kg/ha",
              None if pd.isna(r.Yield_z) else f"{r.Yield_z:+.2f} SD vs own average", delta_color="off", delta_arrow="off",
              help="The selected granary's reported annual yield for the reference year, compared with its own history.")
    _pv = panel_h[_LAYER_COL["Seasonal Rainfall"]].get(year, np.nan) if panel_h is not None else np.nan
    k2.metric(f"{g} · Seasonal rainfall {year}", "no data" if pd.isna(_pv) else f"{_pv:,.0f} mm",
              help="The selected granary's total seasonal rainfall for the reference year, from the annual panel.")
    _tv = panel_h[_LAYER_COL["Mean Temperature"]].get(year, np.nan) if panel_h is not None else np.nan
    k3.metric(f"{g} · Mean temperature {year}", "no data" if pd.isna(_tv) else f"{_tv:.1f} °C",
              help="The selected granary's average temperature for the reference year, from the annual panel.")
    k4.metric(f"{g} vs national average", "n/a" if pd.isna(r.Yield) or pd.isna(nat_yield) else f"{(r.Yield / nat_yield - 1) * 100:+.1f}%",
              "national comparison", delta_color="off", delta_arrow="off",
              help="The selected granary's reference-year yield against the mean of all granaries' long-run averages — labelled as a national comparison, not a granary result.")

    # ---- the granary's own map, coloured by one of five indicators (same folium street/satellite basemap as the overview)
    st.markdown(f"### {g} · field map")
    layer = st.radio("Colour map by", GRANARY_LAYERS, horizontal=True, key="p1_layer",
                     help="Reported Yield, Seasonal Rainfall, Mean Temperature, Crop Greenness (EVI) and Crop Greenness (NDVI) for the selected granary in the reference year. "
                          "Out-of-range greenness values are treated as missing (grey), never zero.")
    _parcels = adminmap.load_parcels()
    _n_fields = len(_parcels[_parcels.District == g]) if _parcels is not None else 0
    if _n_fields:
        _ha = float(_parcels[_parcels.District == g].area_ha.sum())
        st.caption(f"The black outline is {g}'s boundary (administrative districts, drawn exactly as stored). "
                   f"The green polygons are its {_n_fields} individual paddy fields (PLANMalaysia parcels, original geometries"
                   + (f", about {_ha:,.0f} ha" if pd.notna(_ha) and _ha > 0 else "") + "). Hover a field for its details.")
    else:
        st.caption(f"No paddy-field parcels are on file for {g} in the geo data; only its boundary is drawn.")
    clicked = _granary_folium_map(D, t_year, year, g, layer)
    r_val = _granary_history(D, g)
    _pv = r_val[_LAYER_COL[layer]].get(year, np.nan) if r_val is not None else np.nan
    if pd.notna(_pv):
        st.caption(f"{g} · {layer} {year}: {_LAYER_FMT[layer].format(_pv)}{_LAYER_UNIT[layer]}. Grey would mean no value for this year.")
    else:
        st.caption(f"{g} has no {layer} value for {year}. This is missing data, not a zero reading.")
    apply_map_click(clicked, f"p1_map_{role}")

    # ---- the granary's own indicator history
    st.markdown(f"### {g} · history")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig = _granary_indicator_chart(D, g, "Reported Yield")
        if fig is not None:
            st.plotly_chart(fig, width="stretch", key="p1_hist_yield")
            st.caption(f"{g}'s own reported yield history. The dotted line is its own average.")
        else:
            st.caption(f"{g} has fewer than two yield records; no trend can be drawn.")
        fig = _granary_indicator_chart(D, g, "Seasonal Rainfall")
        if fig is not None:
            st.plotly_chart(fig, width="stretch", key="p1_hist_rain")
            st.caption(f"{g}'s own seasonal rainfall history. The dotted line is its own average.")
        else:
            st.caption(f"{g} has no rainfall history on file.")
        fig = _granary_indicator_chart(D, g, "Mean Temperature")
        if fig is not None:
            st.plotly_chart(fig, width="stretch", key="p1_hist_temp")
            st.caption(f"{g}'s own mean-temperature history. The dotted line is its own average.")
        else:
            st.caption(f"{g} has no temperature history on file.")
    with c2:
        for key_name, label in (("Crop Greenness (EVI)", "EVI"), ("Crop Greenness (NDVI)", "NDVI")):
            fig = _granary_indicator_chart(D, g, key_name)
            if fig is not None:
                st.plotly_chart(fig, width="stretch", key=f"p1_hist_{label.lower()}")
                st.caption(f"{g}'s own peak greenness ({label}) history. The dotted line is its own average. Values outside the 0–1 range are treated as missing.")
            else:
                st.caption(f"{g} has no {label} history on file.")

    # ---- satellite observations for this granary (missing stated as missing)
    st.markdown(f"### {g} · satellite observations")
    nd = D.cond[D.cond.District == g]
    if len(nd) and pd.notna(nd.iloc[0].As_of):
        s = nd.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Observation date", str(pd.Timestamp(s.As_of).date()))
        m2.metric("Latest NDVI", "no reading" if pd.isna(s.Last_NDVI) else f"{s.Last_NDVI:.2f}")
        m3.metric("Recent status", str(s.Recent_status) if pd.notna(s.Recent_status) else "not recorded")
        if pd.isna(s.Last_NDVI):
            st.caption("The NDVI reading is missing for this granary (no reading on file), which is missing data, not a low reading.")
    else:
        st.caption(f"No dated satellite observation is on file for {g}. The crop-condition check cannot be applied.")
    _render_followup_card(D, g, r, t_year)

    # ---- the granary investigation (existing profile: history, coverage, evidence, next steps)
    st.divider()
    P.render_granary_profile(D)


def _validator_coverage_map(D):
    """Validator Step 1: the NATIONAL coverage map (satellite + yield) the data-quality audit needs."""
    from . import explain, portfolio as P
    from .ui import apply_map_click
    t_year = P.assess(D, P.ref_year(D))
    _status_summary_strip(t_year)
    st.caption("Status is assigned by CTS rules. The register below lists every granary's satellite and yield evidence for the reference year.")
    year = P.year_picker(D, st, label="Reference Year", key="map_year_w")

    snap_ndvi = t_year.set_index("Granary").NDVI
    snap_date = pd.to_datetime(D.AS_OF, errors="coerce") if getattr(D, "AS_OF", None) else pd.NaT
    series_last = _latest_ndvi_by_field(str(Path(D.DATA_DIR) / "ndvi_district_decade.csv"),
                                        (Path(D.DATA_DIR) / "ndvi_district_decade.csv").stat().st_mtime if (Path(D.DATA_DIR) / "ndvi_district_decade.csv").exists() else 0.0)
    ndvi_vals = _field_ndvi(D, snap_ndvi, snap_date, series_last)
    colour_mode = st.radio("Colour fields by", ["Condition", "NDVI"], horizontal=True, key="map_colour_mode",
                           help="Condition: the operational screening condition assigned by CTS rules. NDVI: satellite greenness (the snapshot while fresh, else the latest clear-sky decade).")
    hit = _condition_map(D, t_year, ndvi_vals, selected=st.session_state.get("granary"), colour_mode=colour_mode, height=520)
    apply_map_click(hit, "p1_map_validator")
    st.caption("Satellite coverage below 45% clear is 'limited': greenness readings for that year are less reliable and the modelling steps should treat them with caution.")

    # register: every granary's satellite and yield evidence, with stage-based guidance
    reg_rows = []
    for r in t_year.itertuples():
        cond = _derive_condition({"Optical_Valid_Fraction": r.Optical, "Recent_status": r.Crop, "Yield_z": r.Yield_z})
        meta = CONDITION_META[cond]
        hst, band = _stage_hst(D, r.Granary)
        if band is not None:
            stage_txt, stage_action = f"{band[0]} · {band[1]}", band[3]
        else:
            stage_txt, stage_action = "between cycles / not estimable from the calendar", meta["action"]
        nd = ndvi_vals.get(r.Granary, (np.nan, ""))
        sat_ev = ("NDVI n/a · " if pd.isna(nd[0]) else f"NDVI {nd[0]:.2f} ({nd[1]}) · ") + ("optical n/a" if pd.isna(r.Optical) else f"optical {r.Optical:.0%} clear")
        sm = GRANARY_META.get(r.Granary)
        reg_rows.append({
            "Paddy Field": r.Granary,
            "State": r.State,
            "Condition": cond,
            "Expected result": meta["expected"],
            "Satellite evidence": sat_ev,
            "Action basis": stage_action,
            "_stage_txt": stage_txt,
            "_hst": hst,
            "_s1": sm["s1"] if sm else "",
            "_s2": sm["s2"] if sm else "",
        })
    reg = pd.DataFrame(reg_rows)
    st.caption("Condition is assigned by CTS rules; Expected result and Action basis are stage-based DOA reference guidance for field confirmation, not instructions.")
    _render_field_register(reg)


def _render_field_register(reg):
    show = reg.drop(columns=[c for c in reg.columns if c.startswith("_")])
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"Paddy Field": st.column_config.TextColumn(width=175),
                                "State": st.column_config.TextColumn(width=100),
                                "Condition": st.column_config.TextColumn(width=165),
                                "Expected result": st.column_config.TextColumn(width=230),
                                "Satellite evidence": st.column_config.TextColumn(width=185),
                                "Action basis": st.column_config.TextColumn(width=260)})


def _render_followup_card(D, g, r, t_year):
    """'Review a paddy field' card for the selected granary: officer follow-up, windows, knowledge reference."""
    cond = _derive_condition({"Optical_Valid_Fraction": r.Optical, "Recent_status": r.Crop, "Yield_z": r.Yield_z})
    meta = CONDITION_META[cond]
    hst, band = _stage_hst(D, g)
    if band is not None:
        stage_txt, stage_action = f"{band[0]} · {band[1]}", band[3]
    else:
        stage_txt, stage_action = "between cycles / not estimable from the calendar", meta["action"]
    sm = GRANARY_META.get(g, {})
    with st.container(border=True):
        st.markdown(f"#### Review a paddy field · {g} ({r.State})")
        st.markdown(f"**Recommended officer follow-up ({cond}):** {stage_action}")
        st.caption(f"Estimated stage: {stage_txt}." + (f" (~{int(hst)} HST from the detected green-up.)" if hst is not None and pd.notna(hst) else ""))
        st.markdown(f"Typical regional window: Season 1 ({sm.get('s1', 'not on file')}) | Season 2 ({sm.get('s2', 'not on file')})")
        st.caption(f"Expected result: {meta['expected']}. Knowledge reference: {STAGE_SOURCE}.")


@st.cache_data(show_spinner=False)
def _map_table(path_stage, path_yield, mtime):
    """Return granary-year yield and Optical_Valid_Fraction for Overview and Map tabs."""
    import os
    if os.path.exists(path_stage):
        d = pd.read_csv(path_stage, usecols=["District", "Year", "Yield_kg_ha", "Optical_Valid_Fraction"])
    else:
        d = pd.read_csv(path_yield)
        d["Optical_Valid_Fraction"] = (
            d["Optical_observed_pct"] / 100.0 if "Optical_observed_pct" in d else np.nan
        )
        d = d[["District", "Year", "Yield_kg_ha", "Optical_Valid_Fraction"]]
    return d