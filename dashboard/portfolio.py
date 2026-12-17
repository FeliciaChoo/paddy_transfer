"""Level 1 (all granaries) and Level 2 (one granary) views for the KPKM Programme Manager.

Everything shown here is computed from CTS's existing data files and rules; no value is invented.

How a granary's status is decided (shown to the user in 'How CTS decides'):
    ▲ Priority review   reported yield is >= 0.75 SD below the granary's OWN average (the screening threshold CTS already used),
                        or the latest satellite crop-condition check says 'behind'.
    ◇ Data to verify
                        less than 45% of satellite windows were clear in the reference year, OR the yield figure jumped 20%+ (rule R08),
                        OR it shares its yield series with another granary (R09), OR the satellite check says 'ahead' (R03 asks to confirm planting dates),
                        OR no yield figure exists for the year.
    ✔ Routine monitoring none of the above.
    ✖ Critical          NOT used: no existing CTS rule supports classifying a granary as critical from this evidence.
'Priority review' is a prompt to look closer, never a verdict that the crop has failed.
"""
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from acts_transfer import governance as gov

from . import bridge, explain
from .explain import STATUS, badge

Z_FLAG = 0.75          # SD from the granary's own average (same threshold CTS already used in the map screening)
OPTICAL_MIN = 0.45     # share of clear-sky satellite windows below which a year is 'limited' (same threshold as before)
LEVEL_KIND = {"review": "review", "data": "nodata", "routine": "ok"}
LEVEL_ORDER = {"review": 0, "data": 1, "routine": 2}
LEVEL_NAME = {"review": "Priority review", "data": "Data to verify", "routine": "Routine monitoring"}
SHORT_NEXT = {"yield_low": "Check history, ask office", "crop_behind": "Field check (rule R01)", "crop_ahead": "Confirm planting dates",
              "jump": "Confirm yield counting", "shared": "Request separate yield data", "opt_low": "Treat greenness cautiously",
              "no_yield": "Obtain missing yield", "routine": "Routine monitoring"}
LEVEL_HELP = {
    "review": "Reported yield is well below this granary's own average, or the latest satellite check says the crop is behind. A prompt to look closer.",
    "data": "The evidence is thin or needs confirming first: few clear satellite images, a suspicious jump in reported yield, or an 'ahead' reading to confirm.",
    "routine": "Nothing in the current evidence calls for extra attention. Keep the normal monitoring round.",
}
CROP_TEXT = {"behind": "Behind expected", "on track": "On track", "ahead": "Ahead of expected"}


# ------------------------------------------------------------------------------------------------------------ shared state
def has(x):
    """True for a real value: pandas turns None into NaN inside a DataFrame, and NaN is truthy."""
    return x is not None and not (isinstance(x, float) and np.isnan(x)) and str(x).strip().lower() not in ("", "nan", "none", "<na>", "nat")


def ref_years(D):
    return sorted(int(y) for y in D.yh.Year.unique())


def ref_year(D):
    """The reference year shared by the overview, the map and the granary profile."""
    ys = ref_years(D)
    y = st.session_state.get("ref_year", ys[-1])
    return y if y in ys else ys[-1]


def year_picker(D, container=None, label="Reference Year", key="ref_year_w"):
    ys = sorted(ref_years(D), reverse=True)
    c = container or st
    v = c.selectbox(label, ys, index=ys.index(ref_year(D)), key=key,
                    help="The harvest year the yield and satellite-coverage figures refer to. Shared by the overview, the map and the granary view.")
    st.session_state["ref_year"] = v
    return v


def go_overview():
    st.session_state["kpkm_page_idx"] = -1
    st.session_state["scroll_top"] = True


def open_granary(g, page=0):
    st.session_state["_pending_granary"] = g
    st.session_state["kpkm_page_idx"] = page
    st.session_state["nav_mode"] = "KPKM Programme Manager"
    st.session_state["scroll_top"] = True


# ------------------------------------------------------------------------------------------------------------ the assessment
def _optical_by_year(D):
    from .tab_map import _map_table
    ds, dy = D.DATA_DIR / "transfer_stage_dataset.csv", D.DATA_DIR / "transfer_yield_dataset.csv"
    if not (ds.exists() or dy.exists()):
        return pd.DataFrame(columns=["District", "Year", "Optical_Valid_Fraction"])
    return _map_table(str(ds), str(dy), (ds if ds.exists() else dy).stat().st_mtime)


def assess(D, year):
    """One row per granary for the reference year, with a status and the plain-language reasons behind it."""
    from .tab_map import GRANARY_META
    optical = _optical_by_year(D)
    opt = optical[optical.Year == year].set_index("District").Optical_Valid_Fraction if len(optical) else pd.Series(dtype=float)
    yh = D.yh[D.yh.Year == year].set_index("District")
    y0, y1 = int(D.yh.Year.min()), int(D.yh.Year.max())
    reg = gov.load()
    coords = {str(r.District): (float(r.Latitude), float(r.Longitude)) for r in D.districts.itertuples()}
    cond = D.cond.set_index("District") if len(D.cond) else pd.DataFrame()
    national = float(yh.Yield.mean()) if len(yh) else np.nan
    rows = []
    for g in D.ALL:
        meta = GRANARY_META.get(g, {"state": "Malaysia", "coords": [4.2, 101.5]})
        r = yh.loc[g] if g in yh.index else None
        y = float(r.Yield) if r is not None and pd.notna(r.Yield) else np.nan
        z = float(r.Yield_z) if r is not None and pd.notna(r.Yield_z) else np.nan
        chg = float(r.Change_pct) if r is not None and pd.notna(r.Change_pct) else np.nan
        jump = bool(r.Flag_large_jump) if r is not None and pd.notna(r.Flag_large_jump) else False
        shared = str(r.Shares_series_with) if r is not None and isinstance(r.Shares_series_with, str) else ""
        o = float(opt[g]) if g in opt.index and pd.notna(opt[g]) else np.nan
        mean = float(D.MEAN_YIELD[g]) if g in D.MEAN_YIELD.index else np.nan

        # latest satellite crop-condition check: describes ONE snapshot, so it is only applied to the latest year (never to history)
        crop, crop_date = None, None
        if year == D.LAST_YEAR and g in cond.index and pd.notna(cond.loc[g, "Recent_status"]):
            crop = str(cond.loc[g, "Recent_status"]).strip().lower()
            crop_date = str(cond.loc[g, "As_of"]) if pd.notna(cond.loc[g, "As_of"]) else None
        ndvi = float(cond.loc[g, "Last_NDVI"]) if g in cond.index and pd.notna(cond.loc[g, "Last_NDVI"]) else np.nan

        reasons = []                                                         # (level, code, evidence, why, next)
        if np.isnan(y):
            reasons.append(("data", "no_yield", f"No reported yield for {year}.", "Without a yield figure the granary cannot be compared.",
                            "Ask the KPKM statistics unit whether the figure is missing or late."))
        if not np.isnan(z) and z <= -Z_FLAG:
            reasons.append(("review", "yield_low", f"Reported yield {y:,.0f} kg/ha is {abs(z):.2f} SD below this granary's own {y0}–{y1} average ({mean:,.0f} kg/ha).",
                            "A yield well below the granary's normal may mean a poor season, or a reporting issue; the figure alone cannot say which.",
                            "Compare with its history (Page 2), then ask the granary office what happened. Rule-based actions are on Page 4."))
        if crop == "behind":
            reasons.append(("review", "crop_behind", "The latest satellite check says crop greenness is behind what is expected for this stage.",
                            "Behind-schedule growth can reduce yield; the satellite cannot say why (rule R01).",
                            "Send a field verification team (rule R01, Page 4)."))
        if crop == "ahead":
            reasons.append(("data", "crop_ahead", "The latest satellite check says crop greenness is ahead of what is expected.",
                            "Early greenness can come from earlier planting rather than a better crop (rule R03).",
                            "Confirm planting dates with the granary office before treating it as good news."))
        if jump:
            reasons.append(("data", "jump", f"Reported yield changed {chg:+.1f}% on {year - 1}.",
                            "Year-to-year jumps of 20% or more often come from a change in how yield was counted, not from the crop (rule R08).",
                            "Confirm how yield was counted before comparing this granary with others."))
        if shared:
            reasons.append(("data", "shared", f"Reports the same yield series as {shared}.",
                            "Two granaries with identical figures are not independent evidence (rule R09).",
                            "Request separate yield reporting if separate decisions are needed."))
        if not np.isnan(o) and o < OPTICAL_MIN:
            reasons.append(("data", "opt_low", f"Only {o:.0%} of satellite windows were clear in {year}.",
                            "With few clear images, satellite greenness for that year is less reliable.",
                            "Lean on reported yield; treat greenness readings for this year with caution."))
        level = "routine"
        if any(x[0] == "data" for x in reasons):
            level = "data"
        if any(x[0] == "review" for x in reasons):
            level = "review"
        pending = [x for x in reasons if x[0] == level]
        nxt = pending[0][4] if pending else "Routine monitoring; no extra attention is indicated by the current evidence."
        nxt_short = SHORT_NEXT[pending[0][1]] if pending else SHORT_NEXT["routine"]
        eff = gov.effective(g, reg)
        lat, lon = coords.get(g, tuple(meta["coords"]))
        rows.append(dict(
            Granary=g, State=meta["state"], Year=year, Yield=y, Yield_z=z, Change_pct=chg, Jump=jump,
            Vs_avg_pct=(y / mean - 1) * 100 if not (np.isnan(y) or np.isnan(mean)) else np.nan,
            Vs_national_pct=(y / national - 1) * 100 if not (np.isnan(y) or np.isnan(national)) else np.nan,
            Optical=o, Crop=crop, Crop_date=crop_date, NDVI=ndvi, Level=level, Reasons=reasons, Next=nxt, Next_short=nxt_short,
            Forecast_source="Validator-approved transfer model" if eff["serves_transfer"] else "Local baseline (season trend)",
            Approved=bool(eff["serves_transfer"]), Lat=lat, Lon=lon,
        ))
    t = pd.DataFrame(rows)
    t["Rank"] = t.Yield.rank(ascending=False, method="min")
    return t


def availability_text(r):
    parts = ["Satellite: n/a" if pd.isna(r.Optical) else (f"Satellite {r.Optical:.0%} clear (limited)" if r.Optical < OPTICAL_MIN else f"Satellite {r.Optical:.0%} clear")]
    if pd.isna(r.Yield):
        parts.append("yield missing")
    elif r.Jump:
        parts.append("yield to verify")
    return " · ".join(parts)


def against_avg_text(r):
    if pd.isna(r.Yield_z):
        return "n/a"
    pos = "below" if r.Yield_z <= -Z_FLAG else ("above" if r.Yield_z >= Z_FLAG else "near")
    return f"{r.Yield_z:+.2f} SD ({pos})"


def status_text(level):
    s = STATUS[LEVEL_KIND[level]]
    return f"{s['icon']} {LEVEL_NAME[level]}"


# ------------------------------------------------------------------------------------------------------------ key findings
def satellite_currency(D):
    cond = D.cond
    n_dated = int(cond.As_of.notna().sum()) if len(cond) else 0
    asof = pd.to_datetime(D.AS_OF, errors="coerce")
    days = int((pd.Timestamp.today().normalize() - asof).days) if pd.notna(asof) else None
    return n_dated, len(cond), D.AS_OF, days


def key_findings(D, t, year):
    f = []
    n_dated, n_cond, as_of, days = satellite_currency(D)
    if days is not None and days > 45:
        f.append(dict(kind="nodata", title="Satellite crop-condition evidence is out of date",
                      detail=f"The newest crop-condition check on file is dated {as_of}, about {days} days ago, and only {n_dated} of {n_cond} granaries record an observation date.",
                      why="Crop-condition readings describe the past, not today's fields.",
                      nxt="Refresh the satellite extraction before using crop-condition readings to commit resources (rule R07)."))
    low = t[t.Level.eq("review") & t.Yield_z.notna()].sort_values("Yield_z")
    if len(low):
        names = "; ".join(f"{r.Granary} ({r.Yield_z:+.2f} SD)" for r in low.itertuples())
        top = t[t.Yield.notna()].sort_values("Yield", ascending=False).iloc[0] if t.Yield.notna().any() else None
        caveat = (f" Note: {top.Granary} has the highest {year} yield nationally but is still below its own average, because its past yields were higher."
                  if top is not None and top.Granary in set(low.Granary) else "")
        f.append(dict(kind="review", title=f"{len(low)} of {len(t)} granaries reported {year} yield well below their own average",
                      detail=names + ". Measured against each granary's own average, not against other granaries." + caveat,
                      why="A granary falling short of its own normal is the first place to ask what happened.",
                      nxt="Open the lowest first. Check its history (Page 2) and rule-based actions (Page 4)."))
    jumps = t[t.Jump]
    if len(jumps):
        names = "; ".join(f"{r.Granary} ({r.Change_pct:+.1f}%)" for r in jumps.itertuples())
        f.append(dict(kind="nodata", title=f"{len(jumps)} granaries show a 20%+ yield jump compared with {year - 1}",
                      detail=names + ".",
                      why="Jumps this large often reflect a change in how yield was counted rather than the crop (rule R08).",
                      nxt="Confirm the counting with the granary authority before ranking these granaries or using their outlook."))
    lim = t[t.Optical.notna() & (t.Optical < OPTICAL_MIN)]
    allopt = _optical_by_year(D)
    hist_low = int((allopt.Optical_Valid_Fraction < OPTICAL_MIN).sum()) if len(allopt) else 0
    if len(lim):
        f.append(dict(kind="nodata", title=f"{len(lim)} granaries had limited satellite visibility in {year}",
                      detail="; ".join(f"{r.Granary} ({r.Optical:.0%} clear)" for r in lim.itertuples()) + ".",
                      why="Cloud cover left too few clear images for reliable greenness readings.",
                      nxt="Rely on reported yield for these; treat satellite readings with caution."))
    elif hist_low:
        f.append(dict(kind="ok", title=f"Satellite visibility was sufficient for every granary in {year}",
                      detail=f"All granaries had at least {OPTICAL_MIN:.0%} clear-sky coverage. (In earlier years, {hist_low} granary-years fell below this.)",
                      why="Enough clear images make greenness readings more dependable.", nxt="No action needed on coverage."))
    reg = gov.load()
    n_app, n_loc, _ = gov.counts(D.ALL, reg)
    f.append(dict(kind="nodata" if n_app < len(D.ALL) else "ok", title=f"{n_app} of {len(D.ALL)} granaries {'has' if n_app == 1 else 'have'} a Validator-approved forecast model",
                  detail=f"The other {n_loc} are served by the validated local baseline (season trend), where the what-if scenarios on Page 3 do not apply.",
                  why="A forecast is only as trustworthy as its sign-off.",
                  nxt="Ask a Model Validator to review the remaining granaries if scenario planning is needed there."))
    ok = t[t.Yield.notna()]
    if len(ok) >= 2:
        hi, lo = ok.loc[ok.Yield.idxmax()], ok.loc[ok.Yield.idxmin()]
        f.append(dict(kind="ok", title=f"{year} yield ranged from {lo.Yield:,.0f} to {hi.Yield:,.0f} kg/ha",
                      detail=f"Highest: {hi.Granary} ({hi.Yield:,.0f}). Lowest: {lo.Granary} ({lo.Yield:,.0f}). Gap: {hi.Yield - lo.Yield:,.0f} kg/ha.",
                      why="Shows the spread between granaries.",
                      nxt="Remember each granary has its own normal; a low absolute yield is not by itself a problem."))
    return f


def _finding_card(c, f):
    with c.container(border=True):
        st.markdown(f'{badge(f["kind"], {"review": "Look closer", "nodata": "Data caution", "ok": "For information"}[f["kind"]])} &nbsp; **{html.escape(f["title"])}**',
                    unsafe_allow_html=True)
        st.write(f["detail"])
        st.caption(f"**Why it matters:** {f['why']}")
        st.caption(f"**Consider:** {f['nxt']}")


# ------------------------------------------------------------------------------------------------------------ the map
def _text_colour(hex_):
    h = hex_.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#0B2117" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#FFFFFF"


def status_map(D, t, selected=None, colour_mode="Status", height=460, zoom_to=None, show_legend=True):
    """Folium map with one marker per granary. Fill = chosen indicator; the glyph inside always shows the status (colour is never the only cue)."""
    import folium
    from branca.element import MacroElement, Template
    from streamlit_folium import st_folium
    from .tab_map import _ndvi_colour, _yield_colour, NO_DATA_COLOUR, YIELD_COLOURS, FIXED_YIELD_EDGES

    m = folium.Map(location=[4.6, 102.0], zoom_start=7, tiles="OpenStreetMap", control_scale=False)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", attr="Tiles &copy; Esri",
                     name="Satellite imagery", overlay=False, control=True).add_to(m)
    for r in t.itertuples():
        if colour_mode == "Status":
            fill = STATUS[LEVEL_KIND[r.Level]]["map"]
        elif colour_mode == "Latest NDVI":
            fill = _ndvi_colour(r.NDVI)
        else:
            fill = _yield_colour(r.Yield / 1000.0 if pd.notna(r.Yield) else np.nan)
        glyph = STATUS[LEVEL_KIND[r.Level]]["icon"]
        ring = "box-shadow:0 0 0 4px #0B2117;" if r.Granary == selected else ""
        icon = folium.DivIcon(icon_size=(26, 26), icon_anchor=(13, 13), html=(
            f'<div style="width:26px;height:26px;border-radius:50%;background:{fill};border:2px solid #FFFFFF;{ring}'
            f'color:{_text_colour(fill)};font:700 13px/22px sans-serif;text-align:center;">{glyph}</div>'))
        yt = "not reported" if pd.isna(r.Yield) else f"{r.Yield:,.0f} kg/ha"
        tip = (f'<div style="font-family:sans-serif;font-size:13px;min-width:210px;"><b>{html.escape(r.Granary)}</b> ({html.escape(r.State)})<br>'
               f'<b>{html.escape(status_text(r.Level))}</b><br>Yield {r.Year}: {yt}<br>{html.escape(against_avg_text(r))}<br>'
               f'{html.escape(availability_text(r))}<br><i>Click to select</i></div>')
        folium.Marker([r.Lat, r.Lon], icon=icon, tooltip=folium.Tooltip(tip, sticky=True),
                      z_index_offset={"review": 2000, "data": 1000, "routine": 0}[r.Level] + (5000 if r.Granary == selected else 0)).add_to(m)
    pts = [[r.Lat, r.Lon] for r in t.itertuples()]
    if zoom_to is not None and zoom_to in set(t.Granary):
        z = t[t.Granary == zoom_to].iloc[0]
        m.fit_bounds([[z.Lat - 0.25, z.Lon - 0.25], [z.Lat + 0.25, z.Lon + 0.25]])
    elif pts:
        m.fit_bounds(pts, padding=(40, 40), max_zoom=9)

    if show_legend:
        if colour_mode == "Status":
            title = "Fill colour = status"
            items = [(STATUS[LEVEL_KIND[k]]["map"], f'{STATUS[LEVEL_KIND[k]]["icon"]} {LEVEL_NAME[k]}') for k in ("review", "data", "routine")]
        elif colour_mode == "Latest NDVI":
            title = "Fill colour = latest NDVI (symbol still shows status)"
            items = [("#EAB308", "&lt; 0.35 sparse"), ("#86EFAC", "0.35–0.50"), ("#15803D", "0.50–0.65 dense"), ("#0E7490", "&gt; 0.65 peak"), (NO_DATA_COLOUR, "no NDVI on file")]
        else:
            b = [1.87] + FIXED_YIELD_EDGES + [4.81]
            title = f"Fill colour = {t.Year.iloc[0] if len(t) else ''} yield, t/ha (symbol still shows status)"
            items = [(YIELD_COLOURS[i], f"{b[i]:.2f}–{b[i + 1]:.2f}") for i in range(5)] + [(NO_DATA_COLOUR, "not reported")]
        rows_ = "".join(f'<div style="margin-bottom:3px;"><span style="background:{c};width:12px;height:12px;display:inline-block;margin-right:7px;border-radius:50%;vertical-align:middle;border:1px solid #fff;"></span>{l}</div>' for c, l in items)
        leg = MacroElement()
        leg._template = Template("{% macro html(this, kwargs) %}"
                                 '<div style="position:fixed;bottom:22px;left:22px;z-index:9999;background:rgba(255,255,255,.97);border:1px solid #DCE3D3;border-radius:10px;'
                                 'padding:10px 14px;font-family:sans-serif;font-size:12px;color:#0B2117;box-shadow:0 4px 14px rgba(0,0,0,.12);">'
                                 f'<div style="font-weight:700;margin-bottom:5px;">{title}</div>{rows_}</div>{{% endmacro %}}')
        m.get_root().add_child(leg)
    folium.LayerControl(position="topright", collapsed=True).add_to(m)
    state = st_folium(m, key=f"statusmap_{colour_mode}_{zoom_to}_{height}", use_container_width=True, height=height, returned_objects=["last_object_clicked_tooltip"])
    tip = str((state or {}).get("last_object_clicked_tooltip") or "")
    hit = next((n for n in sorted(t.Granary, key=len, reverse=True) if n in tip), None) if tip else None
    return hit


# ------------------------------------------------------------------------------------------------------------ LEVEL 1
# National indicator map: the granary polygons coloured by one of six layers (yield, rainfall, temperature, EVI, NDVI,
# operational screening condition). Missing values are grey and labelled 'no value' — never zero.
INDICATOR_LAYERS = ["Reported Yield", "Seasonal Rainfall", "Mean Temperature", "Crop Greenness (EVI)", "Crop Greenness (NDVI)", "Operational Screening Condition"]
_PANEL_COL = {"Reported Yield": "Yield_kg_ha", "Seasonal Rainfall": "Rain_mm", "Mean Temperature": "Mean_Temp_C",
              "Crop Greenness (EVI)": "EVI_mean", "Crop Greenness (NDVI)": "NDVI_mean"}
_LAYER_UNIT = {"Reported Yield": " kg/ha", "Seasonal Rainfall": " mm", "Mean Temperature": " °C", "Crop Greenness (EVI)": "", "Crop Greenness (NDVI)": ""}
_LAYER_FMT = {"Reported Yield": "{:,.0f}", "Seasonal Rainfall": "{:,.0f}", "Mean Temperature": "{:.1f}",
              "Crop Greenness (EVI)": "{:.2f}", "Crop Greenness (NDVI)": "{:.2f}"}
_LAYER_HELP = {
    "Reported Yield": "The reported annual yield of every granary in the reference year.",
    "Seasonal Rainfall": "Total seasonal rainfall per granary-year, from the annual panel. Granary-years without a figure are grey.",
    "Mean Temperature": "Average temperature per granary-year, from the annual panel. Granary-years without a figure are grey.",
    "Crop Greenness (EVI)": "Peak growing-season greenness (EVI satellite index) per granary-year. Out-of-range values are treated as missing, not zero.",
    "Crop Greenness (NDVI)": "Peak growing-season greenness (NDVI satellite index) per granary-year. Out-of-range values are treated as missing, not zero.",
    "Operational Screening Condition": "The operational screening condition assigned by CTS rules (limited satellite visibility, declining vegetation, etc.).",
}
CONDITION_RGB = {"Inspect declining vegetation": [220, 38, 38], "Limited satellite visibility": [139, 149, 165], "Confirm establishment": [234, 179, 8],
                 "Review harvest progress": [126, 34, 206], "Maintain field surveillance": [14, 116, 144], "Routine monitoring": [21, 128, 61]}


def _condition_of(r):
    from .tab_map import _derive_condition
    return _derive_condition({"Optical_Valid_Fraction": r.Optical, "Recent_status": r.Crop, "Yield_z": r.Yield_z})


def indicator_frame(D, t, year, layer):
    """One row per granary with polygons, plus the chosen layer's value (NaN when genuinely missing)."""
    from .tab_overview import _panel_indicators
    panel = _panel_indicators()
    base = t[["Granary", "State", "Yield", "Optical", "Crop", "Yield_z", "Lat", "Lon"]].copy()
    base = base.rename(columns={"Granary": "District", "Yield": "Yield_kg_ha", "Lat": "Latitude", "Lon": "Longitude"})
    if layer in _PANEL_COL:
        col = _PANEL_COL[layer]
        if panel is not None and col in panel.columns:
            v = panel[panel.Year == year].set_index("District")[col]
            base[col] = base.District.map(v)
        else:
            base[col] = np.nan
        base["Note"] = np.where(base[col].isna(), "", f"{year} value from the annual panel")
        spec = dict(col=col, kind="cont", fmt=_LAYER_FMT[layer], unit=_LAYER_UNIT[layer], low="lower", high="higher",
                    meaning=_LAYER_HELP[layer])
    elif layer == "Reported Yield":
        base["Note"] = np.where(base.Yield_kg_ha.isna(), "", f"reported {year}")
        spec = dict(col="Yield_kg_ha", kind="cont", fmt="{:,.0f}", unit=" kg/ha", low="lower yield", high="higher yield",
                    meaning="The reported annual yield in the reference year. Grey = not reported.")
    else:  # Operational Screening Condition
        from .tab_map import CONDITION_META
        base["condition_label"] = base.apply(_condition_of, axis=1)
        base["Note"] = base.condition_label.map(lambda c: CONDITION_META.get(c, {}).get("expected", ""))
        spec = dict(col="condition_label", kind="cat", colours={k: CONDITION_RGB[k] for k in CONDITION_RGB},
                    meaning="The operational screening condition assigned by CTS rules. Grey = no value could be derived.")
    frame = D.fp.merge(base, on="District", how="right")
    if frame.Latitude.isna().all() and len(base):                       # polygons carry no centre: fall back to the register
        frame = base.assign(polygon=None)
    return frame, spec


def _national_indicator_map(D, t, year, layer, selected=None, height=520, key="ov_ind_map"):
    """All granaries at once, on the SAME folium street/satellite basemap as the rest of the dashboard
    (OpenStreetMap + Esri World Imagery, with the layer switch). The administrative district(s) of each granary are
    filled by the chosen layer; click a marker to select the granary. Missing values are grey, never zero."""
    import folium
    from branca.element import MacroElement, Template
    from streamlit_folium import st_folium
    from . import adminmap
    from .tab_map import CONDITION_META, _ndvi_colour, NO_DATA_COLOUR

    frame, spec = indicator_frame(D, t, year, layer)
    col = spec["col"]
    # itertuples() renames columns with spaces/parentheses; map the value column to a safe attribute name
    safe = "val" if col in frame.columns else "_val"
    frame = frame.rename(columns={col: safe}) if safe == "val" else frame.assign(_val=frame[col])
    col = safe

    m = folium.Map(location=[4.6, 102.0], zoom_start=7, tiles="OpenStreetMap", control_scale=False)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", attr="Tiles &copy; Esri",
                     name="Satellite imagery", overlay=False, control=True).add_to(m)

    # ---- geographic overlays: state base + each granary's administrative district(s), same source as the original map
    adm = adminmap.load()
    if adm is not None and not adm[0].empty:
        parts, pts_df, base = adm
        for r in base.itertuples():
            folium.Polygon(r.polygon, fill=True, fill_color="#E9EDF3", fill_opacity=0.55, color="#6E7887", weight=1,
                           tooltip=str(r.State)).add_to(m)

    def _fill_colour(row):
        v = getattr(row, col)
        if pd.isna(v):
            return NO_DATA_COLOUR.lstrip("#")
        if layer == "Operational Screening Condition":
            c = CONDITION_META.get(v, {}).get("color", "#8B95A5")
            return c.lstrip("#")
        return "15803D"

    # continuous layers use a fixed ramp between the year's min and max so colours stay readable
    has = frame[col].notna()
    lo = hi = None
    if spec["kind"] == "cont" and has.any():
        lo, hi = float(frame.loc[has, col].min()), float(frame.loc[has, col].max())
    RAMP = ["#440154", "#3B528B", "#21908D", "#5EC962", "#FDE725"]

    def _ramp(v):
        t = 0.5 if hi is None or hi <= lo else (v - lo) / (hi - lo)
        i = min(int(t * (len(RAMP) - 1)), len(RAMP) - 2)
        f = t * (len(RAMP) - 1) - i
        a, b = RAMP[i], RAMP[i + 1]
        out = "".join(f"{int(int(a[k:k+2], 16) + f * (int(b[k:k+2], 16) - int(a[k:k+2], 16))):02x}" for k in (1, 3, 5))
        return out

    # granary outlines + markers (one marker per granary, at its registered centre)
    if adm is not None and not adm[0].empty:
        parts, pts_df, base = adm
        for r in frame.itertuples():
            g = r.District
            fill = _fill_colour(r)
            if spec["kind"] == "cont" and pd.notna(getattr(r, col)) and layer != "Operational Screening Condition" and layer != "Reported Yield":
                fill = _ramp(float(getattr(r, col)))
            sel = g == selected
            for pr in parts[parts.District == g].itertuples():
                folium.Polygon(pr.polygon, fill=True, fill_color=fill, fill_opacity=0.45,
                               color="#0B2117" if sel else "#282828", weight=4 if sel else 2,
                               tooltip=f"{g} · {pr.Admin}").add_to(m)
            c = pts_df[pts_df.District == g].iloc[0]
            val = getattr(r, col)
            fmt = spec.get("fmt", "{}")
            unit = spec.get("unit", "")
            shown = "no value" if pd.isna(val) else fmt.format(val) + unit
            folium.Marker([float(c.Latitude), float(c.Longitude)],
                          icon=folium.DivIcon(icon_size=(12, 12), icon_anchor=(6, 6), html=(
                              f'<div style="width:12px;height:12px;border-radius:50%;background:{("#" + fill) if len(fill) == 6 else fill};'
                              f'border:2px solid #FFFFFF;{"box-shadow:0 0 0 4px #0B2117;" if sel else ""}"></div>')),
                          tooltip=folium.Tooltip(f'<div style="font-family:sans-serif;font-size:13px;min-width:190px;"><b>{html.escape(g)}</b> '
                                                 f'({html.escape(str(r.State))})<br>{html.escape(layer)} {year}: <b>{html.escape(shown)}</b><br><i>Click to select</i></div>', sticky=True),
                          z_index_offset=5000 if sel else 0).add_to(m)
    pts = frame[["Latitude", "Longitude"]].dropna().values.tolist()
    if pts:
        m.fit_bounds(pts, padding=(40, 40), max_zoom=9)

    # ---- legend (the same fixed legend card the dashboard has always shown)
    if layer == "Operational Screening Condition":
        title = "Operational screening condition"
        items = [(meta["color"], label) for label, meta in CONDITION_META.items()] + [(NO_DATA_COLOUR, "no value")]
    else:
        title = f"{layer} · {year}"
        if lo is None:
            items = [(NO_DATA_COLOUR, "no value")]
        else:
            fmt = spec.get("fmt", "{}")
            unit = spec.get("unit", "")
            items = [(RAMP[i], f"{fmt.format(lo + (hi - lo) * i / 4)}{unit} – {fmt.format(lo + (hi - lo) * (i + 1) / 4)}{unit}" if i < 4
                      else fmt.format(hi) + unit) for i in range(5)] + [(NO_DATA_COLOUR, "no value")]
    rows_ = "".join(f'<div style="margin-bottom:3px;"><span style="background:{c};width:12px;height:12px;display:inline-block;margin-right:7px;border-radius:3px;vertical-align:middle;border:1px solid #666;"></span>{l}</div>'
                    for c, l in [(("#" + c) if not str(c).startswith("#") and len(str(c)) == 6 else c, l) for c, l in items])
    leg = MacroElement()
    leg._template = Template("{% macro html(this, kwargs) %}"
                             '<div style="position:fixed;bottom:22px;left:22px;z-index:9999;background:rgba(255,255,255,.97);border:1px solid #DCE3D3;border-radius:10px;'
                             'padding:10px 14px;font-family:sans-serif;font-size:12px;color:#0B2117;box-shadow:0 4px 14px rgba(0,0,0,.12);">'
                             f'<div style="font-weight:700;margin-bottom:5px;">{html.escape(title)}</div>{rows_}</div>{{% endmacro %}}')
    m.get_root().add_child(leg)
    folium.LayerControl(position="topright", collapsed=True).add_to(m)

    state = st_folium(m, key=f"{key}_{layer}", use_container_width=True, height=height, returned_objects=["last_object_clicked_tooltip"])
    tip = str((state or {}).get("last_object_clicked_tooltip") or "")
    hit = next((n for n in sorted(frame.District, key=len, reverse=True) if n in tip), None) if tip else None
    if layer == "Operational Screening Condition":
        counts = frame[col].value_counts()
        st.caption(" · ".join(f"{k}: {int(v)}" for k, v in counts.items()))
    else:
        n_ok = int(frame[col].notna().sum())
        st.caption(f"{n_ok} of {len(frame)} granaries have a {layer} value for {year}; the rest are grey (no value).")
    return hit


def _comparison_table(t, year, sort_by):
    d = t.copy()
    d["_o"] = d.Level.map(LEVEL_ORDER)
    if sort_by == "Needs attention first":
        d = d.sort_values(["_o", "Yield_z"], na_position="last")
    elif sort_by == "Annual yield (low to high)":
        d = d.sort_values("Yield")
    elif sort_by == "Annual yield (high to low)":
        d = d.sort_values("Yield", ascending=False)
    elif sort_by == "State":
        d = d.sort_values(["State", "Granary"])
    else:
        d = d.sort_values("Granary")
    d = d.reset_index(drop=True)
    show = pd.DataFrame({
        "Status": d.Level.map(status_text),
        "Granary": d.Granary,
        "State": d.State,
        f"Annual yield {year} (kg/ha)": d.Yield.round(0),
        "Vs own average": d.apply(against_avg_text, axis=1),
        "Recommended attention": d.Next_short,
        "Data availability": d.apply(availability_text, axis=1),
    })
    return d, show


def _style_status(show):
    def colour(v):
        for k, lvl in (("Priority review", "review"), ("Data to verify", "nodata"), ("Routine", "ok")):
            if k in str(v):
                s = STATUS[lvl]
                return f"background-color:{s['bg']};color:{s['fg']};font-weight:600;"
        return ""
    return show.style.map(colour, subset=["Status"])


def render_overview(D):
    explain.page_header(
        "All-Granary Overview",
        "Start here. A one-screen picture of every paddy granary: which are doing as usual, which deserve a closer look, and where the evidence is too thin to judge.",
        "Then: pick a granary to investigate → check the evidence on Pages 1–3 → consider actions on Page 4.")
    c_year, _c_state = st.columns([1, 3])
    year = year_picker(D, c_year)
    t = t_all = assess(D, year)
    counts = t_all.Level.value_counts()

    # ---- A. national indicators (all computable from existing data)
    n_g = len(t_all)
    k = st.columns(5)
    k[0].metric("Granaries covered", n_g, help="Every granary with yield records in CTS.")
    k[1].metric(f"With {year} yield data", int(t_all.Yield.notna().sum()), help="Granaries with a reported annual yield for the reference year.")
    k[2].metric("▲ Priority review", int(counts.get("review", 0)), help=LEVEL_HELP["review"])
    k[3].metric("◇ Data to verify", int(counts.get("data", 0)), help=LEVEL_HELP["data"])
    k[4].metric("Latest reference year", ref_years(D)[-1], help="The most recent year with reported yield.")

    n_dated, n_cond, as_of, days = satellite_currency(D)
    if days is not None and days > 45:
        explain.warn(f"Satellite crop-condition readings are historical: the newest on file is dated {as_of} (about {days} days ago; only {n_dated} of {n_cond} granaries record a date). "
                     "Yield figures are unaffected. Refresh the satellite data before acting on crop-condition readings.")
    explain.wwsn(
        what=f"Each row is one granary for {year}; every granary is always shown. 'Status' is a screening result from existing CTS rules (see 'How CTS decides' at the bottom), not a diagnosis.",
        why="Programme resources are limited. A single comparison shows where a closer look is most worthwhile.",
        so_what="Priority review means 'look here first'. Data to verify means 'confirm the figures before judging'. Routine means nothing stands out.",
        next_="Read the key findings, then open the granary you want to investigate.", card=True)

    # ---- D. key findings
    st.markdown("### Key findings")
    fs = key_findings(D, t_all, year)
    cols = st.columns(2, gap="medium")
    fs = sorted(fs, key=lambda f: {"review": 0, "nodata": 1, "ok": 2}[f["kind"]])
    for i, f in enumerate(fs):
        _finding_card(cols[i % 2], f)

    # ---- B. comparison table
    st.markdown("### Compare all granaries")
    st.caption("Click a column heading to sort, or click a row's left edge to select it. Each granary is compared with its own history, because paddy schemes differ.")
    sort_by = st.selectbox("Sort by", ["Needs attention first", "Annual yield (low to high)", "Annual yield (high to low)", "State", "Granary name"], key="ov_sort")
    d, show = _comparison_table(t, year, sort_by)
    ev = st.dataframe(_style_status(show), hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="ov_table",
                      column_config={"Status": st.column_config.TextColumn(width=140), "Granary": st.column_config.TextColumn(width=185), "State": st.column_config.TextColumn(width=105),
                                     f"Annual yield {year} (kg/ha)": st.column_config.NumberColumn("Yield (kg/ha)", format="%d", width=85, help=f"Reported annual yield, {year}"),
                                     "Vs own average": st.column_config.TextColumn(width=110, help="Yield compared with this granary's own average, in standard deviations (SD). " + explain.term("SD")),
                                     "Recommended attention": st.column_config.TextColumn(width=175, help="Short next step. The full explanation is in the granary investigation (Page 1) and the action plan (Page 4)."),
                                     "Data availability": st.column_config.TextColumn(width=150, help="Share of clear-sky satellite windows in the year, and whether the yield figure needs checking.")})
    rows = ev.selection.rows if ev and getattr(ev, "selection", None) else []
    names = list(d.Granary)
    clicked_row = names[rows[0]] if rows and rows[0] < len(names) else None
    if clicked_row and clicked_row != st.session_state.get("_ov_last_row"):          # a new row click drives the picker; later manual picks are respected
        st.session_state["ov_pick"] = clicked_row
    st.session_state["_ov_last_row"] = clicked_row
    if st.session_state.get("ov_pick") not in names:
        st.session_state["ov_pick"] = st.session_state.get("granary") if st.session_state.get("granary") in names else names[0]
    c1, c2 = st.columns([2, 1])
    pick = c1.selectbox("Granary to investigate", names, key="ov_pick",
                        help="Choosing a granary here does not change anything else until you press the button.")
    c2.write("")
    c2.button(f"Investigate {pick} →", key="ov_go", type="primary", width="stretch", on_click=open_granary, args=(pick, 0))

    # ---- C. map: all granaries, coloured by one of six layers
    st.markdown("### Where the granaries are")
    explain.wwsn(what=f"Every granary across Peninsular Malaysia at once, coloured by the chosen layer. All six layers use actual data for {year}; granaries without a value are grey, never zero.",
                 why="A national view shows whether a condition is clustered in one region or spread across the country, before you open an individual granary.",
                 so_what="Colour similarity is not proof of a shared cause; neighbouring granaries may share weather but differ in management.",
                 next_="Pick a layer, click a granary, then press 'Investigate' below the table.")
    colour_mode = st.radio("Colour map by", INDICATOR_LAYERS, horizontal=True, key="ov_colour",
                           help=" · ".join(f"{l}: {_LAYER_HELP[l]}" for l in INDICATOR_LAYERS))
    if colour_mode in ("Crop Greenness (EVI)", "Crop Greenness (NDVI)"):
        explain.note("Greenness values outside the physical 0–1 range of the satellite index are treated as missing (grey), not zero. "
                     "The value is the peak growing-season greenness of the granary-year, not a current snapshot.")
    elif colour_mode == "Reported Yield":
        explain.note(f"The reference-year ({year}) reported yield. Grey = not reported, which is missing data, not a zero yield.")
    hit = _national_indicator_map(D, t, year, colour_mode, selected=st.session_state.get("granary"))
    from .ui import apply_map_click
    apply_map_click(hit, "overview_map")

    with st.expander("How CTS decides each status (and what it does not do)"):
        st.markdown(
            f"- **▲ Priority review**: reported yield is at least {Z_FLAG} SD below the granary's **own** average, or the latest satellite crop-condition check says *behind*.\n"
            f"- **◇ Data to verify**: fewer than {OPTICAL_MIN:.0%} of satellite windows were clear in the year, or the yield figure jumped 20%+ on the previous year (rule R08), "
            "or two granaries share one yield series (R09), or the satellite check says *ahead* (R03 asks to confirm planting dates), or no yield was reported.\n"
            "- **✔ Routine monitoring**: none of the above.\n"
            "- **✖ Critical** is **not used**: no existing CTS rule supports calling a granary critical from this evidence.\n\n"
            "Status is shown in this order of precedence: Priority review, then Data to verify, then Routine. All thresholds are the screening thresholds already in CTS. "
            "The status never says a crop has failed. It says where to look first. The satellite check applies only to the latest year; earlier years use yield and satellite coverage only.")


# ------------------------------------------------------------------------------------------------------------ LEVEL 2
def render_granary_banner(D, page_note=None):
    """Always tells the user which granary they are investigating, and offers the way back to the overview."""
    g = st.session_state["granary"]
    year = ref_year(D)
    t = assess(D, year)
    r = t[t.Granary == g].iloc[0]
    left, right = st.columns([5, 1.4], vertical_alignment="center")
    left.markdown(f'<div class="acts-where">Investigating: <b>{html.escape(g)}</b> · {html.escape(r.State)} · Reference year <b>{year}</b> &nbsp; '
                  f'{badge(LEVEL_KIND[r.Level], LEVEL_NAME[r.Level])}'
                  + (f'<span style="opacity:.8;font-size:12.5px;"> &nbsp; {html.escape(page_note)}</span>' if page_note else "") + '</div>', unsafe_allow_html=True)
    right.button("← All-granary overview", key=f"back_ov_{st.session_state.get('kpkm_page_idx')}", on_click=go_overview, width="stretch")


def _history_chart(D, g, year):
    h = D.yh[D.yh.District == g].sort_values("Year")
    nat = D.yh.groupby("Year").Yield.mean()
    fig = go.Figure()
    fig.add_scatter(x=nat.index, y=nat.values, mode="lines", name="Average of all granaries", line=dict(color="#94A3B8", dash="dot", width=2))
    fig.add_scatter(x=h.Year, y=h.Yield, mode="lines+markers", name=f"{g} (reported)", line=dict(color="#15803D", width=3))
    if g in D.MEAN_YIELD.index:
        fig.add_hline(y=float(D.MEAN_YIELD[g]), line_dash="dash", line_color="#475569", annotation_text="its own average", annotation_position="bottom left")
    sel = h[h.Year == year]
    if len(sel):
        fig.add_scatter(x=sel.Year, y=sel.Yield, mode="markers", name=f"Reference year {year}", marker=dict(size=15, color="rgba(0,0,0,0)", line=dict(color="#0B2117", width=3)))
    jmp = h[h.Flag_large_jump]
    if len(jmp):
        fig.add_scatter(x=jmp.Year, y=jmp.Yield, mode="markers", name="Jump of 20%+ (verify counting)", marker=dict(size=13, symbol="diamond-open", color="#D97706", line=dict(width=2)))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Yield (kg/ha)", xaxis=dict(dtick=1), legend=dict(orientation="h", y=-0.28), plot_bgcolor="#FFFFFF")
    return fig


def _coverage_chart(D, g, year):
    o = _optical_by_year(D)
    o = o[o.District == g].sort_values("Year")
    if o.empty:
        return None
    fig = go.Figure(go.Bar(x=o.Year, y=o.Optical_Valid_Fraction * 100, marker_color=["#D97706" if v < OPTICAL_MIN else "#15803D" for v in o.Optical_Valid_Fraction],
                           marker_line_color=["#0B2117" if y == year else "rgba(0,0,0,0)" for y in o.Year], marker_line_width=[3 if y == year else 0 for y in o.Year],
                           hovertemplate="%{x}: %{y:.0f}% clear<extra></extra>"))
    fig.add_hline(y=OPTICAL_MIN * 100, line_dash="dot", line_color="#B45309")
    fig.update_layout(height=240, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(title="Clear-sky windows (%)", range=[0, 105]), xaxis=dict(dtick=1), plot_bgcolor="#FFFFFF", showlegend=False)
    return fig


def render_granary_profile(D):
    """Level 2: a focused view of the selected granary, always carrying the reference year."""
    g = st.session_state["granary"]
    year = ref_year(D)
    t = assess(D, year)
    r = t[t.Granary == g].iloc[0]
    st.markdown(f"### Granary investigation · {g}")
    st.caption(f"{r.State} · reference year {year}. Change the granary in the sidebar, on the map, or from the overview.")
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        st.markdown(f"**1 · Yield and historical comparison** &nbsp; {badge(LEVEL_KIND[r.Level], LEVEL_NAME[r.Level])}", unsafe_allow_html=True)
        k = st.columns(3)
        k[0].metric(f"Yield {year} (kg/ha)", "n/a" if pd.isna(r.Yield) else f"{r.Yield:,.0f}", help="Reported annual yield for the reference year.")
        k[1].metric("Vs own average", "n/a" if pd.isna(r.Vs_avg_pct) else f"{r.Vs_avg_pct:+.1f}%", None if pd.isna(r.Yield_z) else f"{r.Yield_z:+.2f} SD", delta_color="off", delta_arrow="off",
                    help="Yield compared with this granary's own average over all reported years. " + explain.term("SD"))
        k[2].metric(f"Rank of {len(t)}", "n/a" if pd.isna(r.Rank) else f"#{int(r.Rank)}", "by yield", delta_color="off", delta_arrow="off", help="1 = highest yield among the granaries in the reference year.")
        st.plotly_chart(_history_chart(D, g, year), width="stretch", key="prof_hist")
        st.caption("Solid green = this granary's reported yield. Dotted grey = average of all granaries. A marked circle is the reference year.")
    with c2:
        st.markdown("**2 · Satellite observation availability**")
        a = st.columns(2)
        a[0].metric(f"Clear-sky coverage {year}", "n/a" if pd.isna(r.Optical) else f"{r.Optical:.0%}", help=explain.term("Clear-sky coverage"))
        a[1].metric("Satellite visibility", "n/a" if pd.isna(r.Optical) else ("Limited" if r.Optical < OPTICAL_MIN else "Good"),
                    f"limited below {OPTICAL_MIN:.0%}", delta_color="off", delta_arrow="off")
        fig = _coverage_chart(D, g, year)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", key="prof_cov")
            st.caption(f"Bars = share of clear-sky satellite windows each year (amber = limited). Dotted line = {OPTICAL_MIN:.0%}; below it, greenness readings are less reliable. Outlined bar = reference year.")
        st.markdown("**3 · Vegetation / field-condition indicators**")
        if not has(r.Crop):
            st.markdown(f"Crop-condition check: **not available for {year}**. The satellite check on file describes one snapshot near the end of {D.LAST_YEAR}; it is not applied to other years.")
        else:
            when = f"as of {r.Crop_date}" if has(r.Crop_date) else "observation date not recorded"
            st.markdown(f"Crop-condition check: **{CROP_TEXT.get(r.Crop, r.Crop)}** ({when}).")
        if pd.notna(r.NDVI):
            st.markdown(f"Latest NDVI: **{r.NDVI:.2f}**. {explain.term('NDVI')} Compare with earlier observations for the same crop stage before judging.")
        else:
            st.markdown("Latest NDVI: **not available** for this granary (no reading on file). This is missing data, not a low reading.")

    st.markdown("**4 · What CTS found, why it matters, and what to consider**")
    if r.Reasons:
        for x in r.Reasons:
            with st.container(border=True):
                st.markdown(f'{badge("review" if x[0] == "review" else "nodata", "Look closer" if x[0] == "review" else "Data to verify")} &nbsp; **{html.escape(x[2])}**', unsafe_allow_html=True)
                st.caption(f"**Why it matters:** {x[3]}")
                st.caption(f"**Consider next:** {x[4]}")
    else:
        st.success(f"✔ Nothing in the current evidence for {g} calls for extra attention in {year}. Keep the normal monitoring round.")
    st.caption(f"Forecast source for this granary: **{r.Forecast_source}**. Full rule-based action list, evidence and decision log: Page 4.")
    st.button("See suggested actions for this granary (Page 4) →", key="prof_to_p4", on_click=open_granary, args=(g, 3))
