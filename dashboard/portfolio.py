"""Level 1 (all granaries) and Level 2 (one granary) views for the KPKM Programme Manager.

Everything shown here is computed from CTS's existing data files and rules; no value is invented.

How a granary's status is decided (shown to the user in 'How CTS decides'):
    ! Priority review   reported yield is >= 0.75 SD below the granary's OWN average (the screening threshold CTS already used),
                        or the latest satellite crop-condition check says 'behind'.
    i Data to verify
                        less than 45% of satellite windows were clear in the reference year, OR the yield figure jumped 20%+ (rule R08),
                        OR it shares its yield series with another granary, OR the satellite check says 'ahead' (confirm planting dates first),
                        OR no yield figure exists for the year.
    ✓ Routine monitoring none of the above.
    ✗ Critical          NOT used: no existing CTS rule supports classifying a granary as critical from this evidence.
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
try:                    # the authoritative R08 jump threshold, from the pipeline that computes the flags
    from pipeline.prepare_app_data import JUMP_PCT as _JUMP_PCT
except Exception:       # pipeline not importable in this deployment: fall back to the documented value
    _JUMP_PCT = 20.0
OPTICAL_MIN = 0.45     # share of clear-sky satellite windows below which a year is 'limited' (same threshold as before)
LEVEL_KIND = {"review": "review", "data": "nodata", "routine": "ok"}
LEVEL_ORDER = {"review": 0, "data": 1, "routine": 2}
LEVEL_NAME = {level: STATUS[kind]["label"] for level, kind in LEVEL_KIND.items()}
SHORT_NEXT = {"yield_low": "Check history, ask office", "crop_behind": "Field check", "crop_ahead": "Confirm planting dates",
              "jump": "Confirm yield counting", "shared": "Request separate yield data", "opt_low": "Treat greenness cautiously",
              "no_yield": "Obtain missing yield", "routine": "Routine monitoring"}
# short lead shown above each intervention in the detail card, by rule id in intervention_rules.csv
ACTION_LEAD = {"R01": "Send field team", "R02": "Confirm water supply", "R03": "Confirm planting dates", "R04": "Prepare harvest logistics", "R05": "Check next-season readiness", "R06": "Check for crop damage", "R07": "Refresh satellite data", "R08": "Confirm yield counting", "R09": "Request separate yield data", "R10": "Extend satellite coverage", "R11": "Obtain planting calendar", "R12": "Hold extra resource allocation", "R13": "Keep routine monitoring", "R14": "Check heat at flowering", "R15": "Check warm-night effects", "R16": "Brief KPKM on low sunlight", "R17": "Check drainage readiness", "R18": "Protect flowering water supply", "R19": "Plan soil test before land prep", "R20": "Escalate verification", "R21": "Investigate unusual shortfall"}
LEVEL_HELP = {
    "review": f"Reported yield is at least {Z_FLAG} SD below this granary's own average, or the latest satellite check says the crop is behind. A prompt to look closer.",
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
            reasons.append(("review", "yield_low", f"Reported yield {y:,.0f} kg/ha is below the {y0}–{y1} average ({mean:,.0f} kg/ha).",
                            f"A yield below the granary's average may mean a poor season, or a reporting issue; the figure alone cannot say which.",
                            "The history charts above show this granary's own reported series; Page 2 adds the replayed forecast and its past accuracy. Then ask the granary office what happened. Rule-based actions are on Page 4."))
        if crop == "behind":
            reasons.append(("review", "crop_behind", "The latest satellite check says crop greenness is behind what is expected for this stage.",
                            "Behind-schedule growth can reduce yield; the satellite cannot say why.",
                            "Send a field verification team (Page 4)."))
        if crop == "ahead":
            reasons.append(("data", "crop_ahead", "The latest satellite check says crop greenness is ahead of what is expected.",
                            "Early greenness can come from earlier planting rather than a better crop (confirm planting dates and varieties with the granary office before reading early greenness as good news).",
                            "Confirm planting dates with the granary office before treating it as good news."))
        if jump:
            reasons.append(("data", "jump", f"Reported yield changed {chg:+.1f}% on {year - 1}.",
                            f"Year-to-year jumps of 20% or more often come from a change in how yield was counted, not from the crop (ask how yield was counted before comparing this granary with others).",
                            "Confirm how yield was counted before comparing this granary with others."))
        if shared:
            reasons.append(("data", "shared", f"Reports the same yield series as {shared}.",
                            f"Two granaries with identical figures are not independent evidence (request separate yield reporting if separate decisions are needed).",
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
    """Plain-English data availability: satellite coverage and yield verification as separate concepts."""
    parts = ["Satellite data: not available" if pd.isna(r.Optical) else (f"Satellite data available ({r.Optical:.0%} clear; limited)" if r.Optical < OPTICAL_MIN else f"Satellite data available ({r.Optical:.0%} clear)")]
    if pd.isna(r.Yield):
        parts.append("yield not reported")
    elif r.Jump:
        parts.append("yield figures need checking")
    return "; ".join(parts)


def against_avg_text(r):
    """Plain-English comparison with the granary's usual yield; the exact SD stays in the table tooltip."""
    if pd.isna(r.Yield_z):
        return "n/a"
    pos = "below" if r.Yield_z <= -Z_FLAG else ("above" if r.Yield_z >= Z_FLAG else "near")
    return {"below": "Below usual", "above": "Above usual", "near": "Near usual"}[pos]


def status_text(level):
    """The manager-facing label, plain text (used inside dataframes and tooltips, where HTML is not rendered).
    The dataframe Styler and the HTML badges colour the same labels elsewhere. Presentation only — the
    internal classification (Level) is unchanged."""
    return SIMPLE_STATUS[level]


# Manager-facing status labels (presentation only; the CTS classification, thresholds and rules are unchanged).
SIMPLE_STATUS = LEVEL_NAME


# Suggested follow-up by classification, mapped from the existing screening evidence — investigation and
# verification first, never a field intervention the evidence has not established.
SUGGESTED_INTERVENTION = {
    "routine": "Continue routine yield monitoring; review performance in the next reporting cycle.",
    "data": "Confirm harvested area and reported production with the granary office; compare reported figures with supporting records before drawing conclusions.",
    "review": "Review the granary's yield history (Page 2) and request an explanation from the granary authority; investigate possible contributing factors before considering programme interventions.",
}
FOLLOW_UP_ROLE = {
    "routine": "Programme Manager",
    "data": "Data Steward",
    "review": "Programme Manager",
}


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
        f.append(dict(kind="nodata", title="Satellite crop information is out of date",
                      detail=f"The newest satellite check on file is dated {as_of}, about {days} days ago, and only {n_dated} of {n_cond} granaries record an observation date.",
                      why="Satellite readings describe the past, not today's fields.",
                      nxt="Refresh the satellite data before using these readings to commit resources."))
    low = t[t.Level.eq("review") & t.Yield_z.notna()].sort_values("Yield_z")
    if len(low):
        names = "; ".join(f"{r.Granary} (below usual)" for r in low.itertuples())
        top = t[t.Yield.notna()].sort_values("Yield", ascending=False).iloc[0] if t.Yield.notna().any() else None
        caveat = (f" Note: {top.Granary} has the highest {year} yield nationally but is still below its own average, because its past yields were higher."
                  if top is not None and top.Granary in set(low.Granary) else "")
        f.append(dict(kind="review", title=f"{len(low)} of {len(t)} granaries reported {year} yield below their own average",
                      detail=names + ". Each granary is compared with its own previous years, not with other granaries." + caveat,
                      why="A granary falling short of its own normal is the first place to ask what happened.",
                      nxt="Open the lowest first. Check its history (Page 2) and suggested actions (Page 4)."))
    jumps = t[t.Jump]
    if len(jumps):
        names = "; ".join(f"{r.Granary} ({r.Change_pct:+.1f}%)" for r in jumps.itertuples())
        f.append(dict(kind="nodata", title=f"{len(jumps)} granaries show an unusually large yield increase compared with {year - 1}",
                      detail=names + ".",
                      why="Changes this large often reflect a change in how yield was counted rather than the crop.",
                      nxt="Confirm the figures with the granary authority before ranking these granaries or using their forecast."))
    lim = t[t.Optical.notna() & (t.Optical < OPTICAL_MIN)]
    allopt = _optical_by_year(D)
    hist_low = int((allopt.Optical_Valid_Fraction < OPTICAL_MIN).sum()) if len(allopt) else 0
    if len(lim):
        f.append(dict(kind="nodata", title=f"{len(lim)} granaries had few clear satellite images in {year}",
                      detail="; ".join(f"{r.Granary} ({r.Optical:.0%} clear)" for r in lim.itertuples()) + ".",
                      why="Cloud cover left too few clear images for reliable greenness readings.",
                      nxt="Rely on reported yield for these; treat satellite readings with caution."))
    elif hist_low:
        f.append(dict(kind="ok", title=f"Cloud-free image coverage was sufficient for every granary in {year}",
                      detail=f"Every granary had at least {OPTICAL_MIN:.0%} clear images. (In earlier years, {hist_low} granary-years fell below this.)",
                      why="Enough clear images make greenness readings more dependable.", nxt="No action needed on coverage."))
    reg = gov.load()
    n_app, n_loc, _ = gov.counts(D.ALL, reg)
    f.append(dict(kind="nodata" if n_app < len(D.ALL) else "ok", title=f"{n_app} of {len(D.ALL)} granaries {'has' if n_app == 1 else 'have'} a Validator-approved forecast",
                  detail=f"The other {n_loc} use a simple trend of their own past yields, where the what-if scenarios on Page 3 do not apply.",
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
        st.markdown(f'{badge(f["kind"], {"review": SIMPLE_STATUS["review"], "nodata": SIMPLE_STATUS["data"], "ok": "For information"}[f["kind"]])} &nbsp; **{html.escape(f["title"])}**',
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
            f'<div style="width:26px;height:26px;border-radius:50%;background:{fill};-webkit-print-color-adjust:exact;print-color-adjust:exact;border:2px solid #FFFFFF;{ring}'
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
INDICATOR_LAYERS = ["Reported Yield", "Annual Rainfall", "Mean Temperature", "Crop Greenness (EVI)", "Crop Greenness (NDVI)", "Operational Screening Condition"]
_PANEL_COL = {"Reported Yield": "Yield_kg_ha", "Annual Rainfall": "Rain_mm", "Mean Temperature": "Mean_Temp_C",
              "Crop Greenness (EVI)": "EVI_mean", "Crop Greenness (NDVI)": "NDVI_mean"}
_LAYER_UNIT = {"Reported Yield": " kg/ha", "Annual Rainfall": " mm", "Mean Temperature": " °C", "Crop Greenness (EVI)": "", "Crop Greenness (NDVI)": ""}
_LAYER_FMT = {"Reported Yield": "{:,.0f}", "Annual Rainfall": "{:,.0f}", "Mean Temperature": "{:.1f}",
              "Crop Greenness (EVI)": "{:.2f}", "Crop Greenness (NDVI)": "{:.2f}"}
D_MEAN_YIELD_LOOKUP = {}     # set per render from D.MEAN_YIELD (the authoritative per-granary historical baseline)

_LAYER_HELP = {
    "Reported Yield": "The reported annual yield of every granary in the reference year.",
    "Annual Rainfall": "Total rainfall over the calendar year per granary (ERA5 reanalysis, summed from daily values). Granary-years without a figure are grey.",
    "Mean Temperature": "Average temperature per granary-year, from the annual panel. Granary-years without a figure are grey.",
    "Crop Greenness (EVI)": "Peak growing-season greenness (EVI satellite index) per granary-year. Out-of-range values are treated as missing, not zero.",
    "Crop Greenness (NDVI)": "Peak growing-season greenness (NDVI satellite index) per granary-year. Out-of-range values are treated as missing, not zero.",
    "Operational Screening Condition": "The operational screening condition assigned by CTS rules (limited satellite visibility, declining vegetation, etc.).",
}
CONDITION_RGB = {"Inspect declining vegetation": [220, 38, 38], "Limited satellite visibility": [139, 149, 165], "Confirm establishment": [234, 179, 8],
                 "Review harvest progress": [126, 34, 206], "Maintain field surveillance": [14, 116, 144], "Routine monitoring": [21, 128, 61]}
# Review-status wording for the legend, with the operational condition as the secondary explanation.
# Presentation only: the condition itself and the review level are computed as before (tab_map._derive_condition
# and portfolio.assess respectively); this map exists so the map legend states which review level each
# condition corresponds to, in the same vocabulary as the KPI cards.
CONDITION_TO_LEVEL = {
    "Inspect declining vegetation": "review",     # yield well below own average, or crop behind
    "Maintain field surveillance": "data",        # crop ahead: confirm the data first (R03)
    "Limited satellite visibility": "data",       # too few clear images: confirm before judging
    "Confirm establishment": "data",              # early window, reading needs confirmation
    "Review harvest progress": "routine",         # stage-based routine follow-up
    "Routine monitoring": "routine",              # everything within the usual range
}
LEVEL_NAME_OF_CONDITION = {
    "Inspect declining vegetation": "Needs Review",
    "Maintain field surveillance": "Check Data First",
    "Limited satellite visibility": "Check Data First",
    "Confirm establishment": "Check Data First",
    "Review harvest progress": "Normal",
    "Routine monitoring": "Normal",
}
CONDITION_LABELS_SHORT = {
    "Inspect declining vegetation": "inspect declining vegetation",
    "Maintain field surveillance": "maintain field surveillance",
    "Limited satellite visibility": "limited satellite visibility",
    "Confirm establishment": "confirm crop establishment",
    "Review harvest progress": "review harvest progress",
    "Routine monitoring": "routine monitoring",
}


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

    level_by = dict(zip(t.Granary, t.Level))

    def _fill_colour(row):
        v = getattr(row, col)
        if layer == "Operational Screening Condition":
            return STATUS[LEVEL_KIND[level_by[row.District]]]["map"].lstrip("#")
        if pd.isna(v):
            return NO_DATA_COLOUR.lstrip("#")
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
                          icon=folium.DivIcon(icon_size=(24, 24), icon_anchor=(12, 12), html=(
                              f'<svg width="24" height="24" viewBox="0 0 24 24">'
                              + ('<circle cx="12" cy="12" r="11" fill="#0B2117"/>' if sel else '')
                              + f'<circle cx="12" cy="12" r="8" fill="#{fill.lstrip("#")}" stroke="#FFFFFF" stroke-width="2"/></svg>')),
                          tooltip=folium.Tooltip(f'<div style="font-family:sans-serif;font-size:13px;min-width:190px;"><b>{html.escape(g)}</b> '
                                                 f'({html.escape(str(r.State))})<br>{html.escape(layer)} {year}: <b>{html.escape(shown)}</b><br><i>Click to select</i></div>', sticky=True),
                          z_index_offset=5000 if sel else 0).add_to(m)
    pts = frame[["Latitude", "Longitude"]].dropna().values.tolist()
    if pts:
        m.fit_bounds(pts, padding=(40, 40), max_zoom=9)

    # ---- legend: categories match the selected layer; duplicate max ticks removed; 'No value' shown only
    # when values are actually missing for this reference year
    n_missing = int(frame[col].isna().sum()) if col in frame.columns else len(frame)
    no_value = [(NO_DATA_COLOUR, "No value")] if n_missing > 0 else []
    if layer == "Operational Screening Condition":
        title = "Review status"
        items = [(STATUS[LEVEL_KIND[k]]["map"], SIMPLE_STATUS[k]) for k in LEVEL_ORDER]
    else:
        title = f"{layer} · {year}"
        if lo is None:
            items = list(no_value)
        else:
            fmt = spec.get("fmt", "{}")
            unit = spec.get("unit", "")
            # four bands lo–hi split into quarters; the top band ends at hi so no tick repeats the maximum
            bands = [f"{fmt.format(lo + (hi - lo) * i / 4)}{unit} – {fmt.format(lo + (hi - lo) * (i + 1) / 4)}{unit}" if i < 3
                     else f"{fmt.format(lo + (hi - lo) * 3 / 4)}{unit} – {fmt.format(hi)}{unit}" for i in range(4)]
            items = [(RAMP[i], bands[i]) for i in range(4)] + list(no_value)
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
        # counts grouped by REVIEW LEVEL (the same grouping as the KPI cards above), so the totals match;
        # the legend entries keep the operational condition as the secondary explanation
        counts = t.Level.value_counts()
        st.caption(" · ".join(f"{SIMPLE_STATUS[k]}: {int(counts.get(k, 0))}" for k in LEVEL_ORDER))
    else:
        n_ok = int(frame[col].notna().sum())
        st.caption(f"{n_ok} of {len(frame)} granaries have a {layer} value for {year}; the rest are grey (no value).")
    return hit


def _comparison_table(t, year, sort_by):
    d = t.copy()
    d["_o"] = d.Level.map(LEVEL_ORDER)
    if sort_by == "Needs Review first":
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
    # Performance metrics only: the suggested intervention/focus is NOT duplicated here — it lives in the
    # master-detail panel beside the table and on Page 4, so the table stays a comparison table.
    show = pd.DataFrame({
        "Status": d.Level.map(status_text),
        "Granary": d.Granary,
        "State": d.State,
        "Yield (kg/ha)": d.Yield.round(0),
        "Own avg": d.Granary.map(D_MEAN_YIELD_LOOKUP).round(0) if D_MEAN_YIELD_LOOKUP else np.nan,
        "Change vs usual (%)": d.apply(_pct_vs_usual, axis=1),
    })
    return d, show


def _pct_vs_usual(r):
    """((current − own average) / own average) × 100, from the authoritative per-granary baseline; NaN-safe."""
    mean = D_MEAN_YIELD_LOOKUP.get(r.Granary, np.nan)
    if pd.isna(r.Yield) or pd.isna(mean) or mean == 0:
        return np.nan
    return (r.Yield / mean - 1) * 100


def _style_status(show):
    def colour(v):
        for k, lvl in ((SIMPLE_STATUS[l], LEVEL_KIND[l]) for l in LEVEL_ORDER):
            if k in str(v):
                s = STATUS[lvl]
                return f"background-color:{s['bg']};color:{s['fg']};font-weight:600;"
        return ""
    return show.style.map(colour, subset=["Status"])


def render_overview(D):
    st.markdown('<style>div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] * {color:#0B2117 !important;}</style>',
                unsafe_allow_html=True)
    """The Programme Manager's All-Granary Overview, in six sections:
    KPI strip -> Top Signals -> map -> Priority Follow-Up Summary -> Compare Granary Performance
    (with filter pills and a master-detail preview) -> single status reference.
    Every value is computed from the existing screening, governance and satellite-currency functions."""
    from acts_transfer import governance as gov

    explain.page_header(
        "All-Granary Overview",
        "See which granaries are doing as usual, which need a closer look, and where the evidence is thin.",
        "Pick a granary, check its evidence on Pages 1–3, then decide actions on Page 4.")
    global D_MEAN_YIELD_LOOKUP
    D_MEAN_YIELD_LOOKUP = D.MEAN_YIELD.to_dict() if hasattr(D, "MEAN_YIELD") else {}
    c_year, _c_state = st.columns([1, 3])
    year = year_picker(D, c_year)
    t = t_all = assess(D, year)
    counts = t_all.Level.value_counts()

    # ------------------------------------------------ SECTION 1 — KPI strip
    reg = gov.load()
    n_app, _n_loc, _n_pend = gov.counts(D.ALL, reg)
    k = st.columns(5)
    k[0].metric("Granaries covered", len(t_all), help="Every granary with yield records in CTS.")
    k[1].metric("With yield data", int(t_all.Yield.notna().sum()), f"for {year}", delta_color="off",
                help=f"Granaries with a reported annual yield for {year}.")
    k[2].metric(SIMPLE_STATUS["review"], int(counts.get("review", 0)), help=LEVEL_HELP["review"])
    k[3].metric(SIMPLE_STATUS["data"], int(counts.get("data", 0)), help=LEVEL_HELP["data"])
    k[4].metric("Validator approved", f"{n_app} / {len(D.ALL)}", help=f"Granaries with a Validator-approved forecast model, out of the {len(D.ALL)} in this overview (from the governance registry).")

    # ------------------------------------------------ SECTION 2 — management-oriented attention alerts
    # Each finding states what happened, why it matters for programme management, and a suggested next step.
    # Colour-coded labels carry the severity (amber = review recommended, blue = verification needed,
    # red = information outdated); rule codes (R07/R08) stay in the collapsed technical-basis expander.
    st.markdown("### What Needs Your Attention?")
    alerts = []
    # the below-average finding must track the screening rule it describes (yield_z <= -Z_FLAG), not the overall
    # review level, which the latest satellite crop check can also trigger for reasons unrelated to yield.
    low = t_all[t_all.Yield_z.notna() & (t_all.Yield_z <= -Z_FLAG)]
    if len(low):
        alerts.append(("#D97706", "#FEF3C7", "#78350F", "Review recommended",
                       f"{len(low)} of {len(t_all)} granaries recorded yields below their historical averages.",
                       f"Affected: {', '.join(low.Granary)}.",
                       "Review their production records and investigate possible reasons for the lower yields."))
    jumps = t_all[t_all.Jump]
    if len(jumps):
        n = len(jumps)
        alerts.append(("#2563EB", "#DBEAFE", "#1E3A8A", "Verification needed",
                       f"{n} granar{'ies' if n != 1 else 'y'} recorded yield increase{'s' if n != 1 else ''} of "
                       f"{_JUMP_PCT:.0f}% or more compared with the previous year.",
                       f"Affected: {', '.join(jumps.Granary)}.",
                       "Verify the reported production figures and calculation methodology before using the increases "
                       "to assess programme performance."))
    n_dated, n_cond, as_of, days = satellite_currency(D)
    if days is not None and days > 45:
        as_of_txt = pd.Timestamp(as_of).strftime("%d %B %Y") if isinstance(as_of, str) else str(as_of)
        alerts.append(("#B91C1C", "#FEE2E2", "#7F1D1D", "Information outdated",
                       "Satellite information needs updating.",
                       f"Latest observation date: {as_of_txt} ({n_dated} of {n_cond} granaries have a dated observation).",
                       "Obtain updated information before using satellite observations to assess current field "
                       "conditions."))
    if alerts:
        cols = st.columns(len(alerts))
        for col, (border, bg, fg, label, headline, why, action) in zip(cols, alerts):
            col.markdown(f'<div style="background:#FFFFFF;border:1px solid #C8D4BC;border-left:4px solid {border};'
                         f'border-radius:10px;padding:14px 16px;height:100%;margin-bottom:10px;">'
                         f'<div style="margin-bottom:4px;"><span style="background:{bg};color:{fg};border:1px solid {border};'
                         f'border-radius:999px;padding:1px 10px;font-size:11.5px;font-weight:700;">{html.escape(label)}</span></div>'
                         f'<div style="font-size:13.5px;font-weight:700;color:#0B2117;line-height:1.35;">{html.escape(headline)}</div>'
                         f'<div style="font-size:12.5px;color:#2B3A31;margin-top:5px;line-height:1.45;">{html.escape(why)}</div>'
                         f'<div style="font-size:12.5px;color:#43544B;margin-top:5px;line-height:1.45;">'
                         f'<b>Suggested action:</b> {html.escape(action)}</div></div>',
                         unsafe_allow_html=True)
        with st.expander("Technical basis for these alerts", expanded=False):
            st.caption(
                f"Below-average finding: yield is at least {Z_FLAG} SD below the granary's own {int(D.yh.Year.min())}–"
                f"{int(D.yh.Year.max())} average (the screening rule behind 'Needs Review'). Yield-increase "
                f"finding: a year-on-year change of {_JUMP_PCT:.0f}% or more (confirm how yield was "
                f"counted). Satellite finding: the newest dated observation is {as_of} ({days} days old; {n_dated} of "
                f"{n_cond} granaries dated). Thresholds and calculations are unchanged; see 'How CTS "
                "decides each review status' at the bottom of this page.")

    # ------------------------------------------------ SECTION 3 — where the granaries are
    st.markdown("### Where the Granaries Are")
    with st.expander("How to read this map", expanded=False):
        st.markdown(
            "**What is drawn.** Each shaded shape is one granary's administrative district boundary; the dot at its "
            "centre marks the granary itself. A black outline highlights the granary currently selected in the sidebar. "
            "The pale grey shapes underneath are the states — they are context, not granaries.\n\n"
            f"**What the colours mean.** With 'Colour map by' set to Review Status (the default), the fill is the "
            f"{year} screening result: amber = Needs Review (yield at least {Z_FLAG} SD below the granary's own average, or the "
            "latest satellite check says the crop is behind — 'inspect declining vegetation'), grey = Check Data First "
            "(confirm the reported data first — crop ahead of schedule or few clear satellite images), "
            "green = Normal (routine monitoring). The counts under the map come from the same results as the cards above. "
            "Switch the toggle to a numeric layer (e.g. Reported Yield) and the fills become "
            "a dark-to-bright scale of that year's values — the map legend (bottom-left) always lists the exact "
            "colour bands in the layer's own units.\n\n"
            "**Grey fill means no value.** A granary with no reported value for that year is grey: missing data, "
            "never a zero reading. The same applies to greenness layers, where values outside the satellite index's "
            "physical 0–1 range are treated as missing.\n\n"
            "**How to investigate.** Hover any granary for its name and the layer's value; click it to select it here "
            "and in the sidebar. Use the layer switch (top-right) between street map and satellite imagery. To find "
            "which granaries need attention: read the amber ones first, then the grey ones — the Priority Follow-Up "
            "Summary below lists exactly which granaries are in each group.")
    # Review Status first and default: the operational view; other layers available in the same toggle
    # Review Status first and default; 'Operational Screening Condition' is the same layer under its technical
    # name, so it is not offered twice — the five indicator layers complete the toggle.
    layer_options = ["Review Status"] + [l for l in INDICATOR_LAYERS if l not in ("Review Status", "Operational Screening Condition")]
    colour_mode = st.radio("Colour map by", layer_options, horizontal=True, key="ov_colour", index=0,
                           help="Review Status: the screening result (Needs Review / Check Data First / Normal). Other layers: the reference-year value; grey = no value.")
    map_layer = "Operational Screening Condition" if colour_mode == "Review Status" else colour_mode
    if map_layer in ("Crop Greenness (EVI)", "Crop Greenness (NDVI)"):
        explain.note("Greenness values outside the physical 0–1 range of the satellite index are treated as missing (grey), not zero. "
                     "The value is the peak growing-season greenness of the granary-year, not a current snapshot.")
    elif map_layer == "Reported Yield":
        explain.note(f"The reference-year ({year}) reported yield. Grey = not reported, which is missing data, not a zero yield.")
    hit = _national_indicator_map(D, t, year, map_layer, selected=st.session_state.get("granary"))
    from .ui import apply_map_click
    apply_map_click(hit, "overview_map")

    # ------------------------------------------------ SECTION 4 — priority follow-up summary
    st.markdown("### Priority Follow-Up Summary")
    fs = key_findings(D, t_all, year)
    _render_followup_summary(t_all, fs)
    st.caption("Follow the existing status order: Needs Review first, then Check Data First, then Normal.")
    _render_followup_entry_point(D, t_all)
    # the non-status findings (coverage, model approval, yield range) in one compact line each
    for f in fs:
        if f["kind"] == "ok" or f["title"].startswith(("Cloud-free image coverage", "Satellite check", f"{n_app} of")):
            st.caption(f'{f["title"]}. {f["why"]}')

    # ------------------------------------------------ SECTION 5 — compare granary performance
    st.markdown("### Compare Granary Performance")
    st.caption(f"Compare the {year} yield of each granary against its own average. The highlighted row is the granary shown on the right.")
    pill = st.radio("Show", ["All", *(SIMPLE_STATUS[l] for l in LEVEL_ORDER)], horizontal=True, key="ov_filter",
                    help="Filters the rows shown. It never changes the status itself — that is calculated by the review rules.")
    d, show = _comparison_table(t, year, "Needs Review first")
    for level in LEVEL_ORDER:
        if pill == SIMPLE_STATUS[level]:
            keep = d.Level.eq(level)
            d, show = d[keep].reset_index(drop=True), show[keep].reset_index(drop=True)
    if len(d) == 0:
        st.info(f"No granaries are in the '{pill}' group for {year}.")
    else:
        names = list(d.Granary)
        if st.session_state.get("ov_pick") not in names:
            st.session_state["ov_pick"] = st.session_state.get("granary") if st.session_state.get("granary") in names else names[0]
        tc, pc = st.columns([3, 2], gap="large")
        with tc:
            pick = st.selectbox("Granary shown in the detail panel", names, key="ov_pick")
            styled = _style_status(show).apply(
                lambda r: ["background-color:#DCEFC2;font-weight:700;" if r.Granary == pick and c != "Status" else ""
                           for c in r.index], axis=1)
            st.dataframe(styled, hide_index=True, width="stretch",
                              column_config={"Status": st.column_config.TextColumn(width=140, help="An initial review result, not a diagnosis. Normal = within the granary's usual range. Check Data First = confirm the reported data first. Needs Review = look here first."),
                                             "Granary": st.column_config.TextColumn(width=185),
                                             "State": st.column_config.TextColumn(width=105),
                                             "Yield (kg/ha)": st.column_config.NumberColumn(format="%d", width=95, help=f"Reported annual yield, {year}"),
                                             "Own avg": st.column_config.NumberColumn(format="%d", width=95, help="Own average in kg/ha over all reported years."),
                                             "Change vs usual (%)": st.column_config.NumberColumn(format="%+.1f", width=95, help="((current yield − own average) / own average) × 100. Negative = below the granary's own usual level."),
                                             "Suggested follow-up": st.column_config.TextColumn(width=160, help="The short next step from the review rule, shown in the detail panel on the right — kept out of the table itself so the comparison stays compact.")})
            fig = go.Figure(go.Bar(
                x=show["Change vs usual (%)"], y=show.Granary, orientation="h",
                marker_color=[STATUS["review"]["border"] if pd.notna(z) and z <= -Z_FLAG else "#475569" for z in d.Yield_z],
                hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
            fig.update_layout(title=f"{year} yield, change vs own average (%)", height=80 + 30 * len(show),
                              margin=dict(l=0, r=10, t=40, b=0), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, width="stretch", key="ov_change_bar")
            st.caption(f"Amber bars: yield is at least {Z_FLAG} SD below the granary's own average (the existing screening rule). "
                       "Other bars are neutral.")
        with pc:
            _render_master_detail(D, t_all, pick, year)

    # ------------------------------------------------ SECTION 6 — single status reference
    # Colour-coded status pills (wording + colour, no symbol characters); the rules themselves are unchanged.
    def _pill(lvl):
        s = STATUS[lvl]
        return (f'<span class="cts-status-legend" style="background:{s["bg"]};color:{s["fg"]};'
                f'border:1px solid {s["border"]};">{html.escape(s["label"])}</span>')
    st.markdown(
        f'<div style="margin:28px 0 20px 0;">Status precedence: {_pill("review")} &nbsp;→&nbsp; {_pill("nodata")} '
        f'&nbsp;→&nbsp; {_pill("ok")}. <span style="font-size:12px;color:#6B7280;">'
        f'Critical is not used: no CTS rule supports it.</span></div>',
        unsafe_allow_html=True)
    with st.expander("How CTS decides each review status", expanded=False):
        st.markdown(
            f"- **{_pill('review')} Needs Review**: reported yield is at least {Z_FLAG} SD below the granary's **own** average from previous years, or the latest satellite check says the crop is *behind* schedule.\n"
            f"- **{_pill('nodata')} Check Data First**: fewer than {OPTICAL_MIN:.0%} clear satellite images in the year, or a yield jump of {_JUMP_PCT:.0f}%+ on the previous year, "
            "or two granaries share one yield series, or the satellite check says *ahead* (confirm planting dates first), or no yield was reported.\n"
            f"- **{_pill('ok')} Normal**: none of the above.\n"
            f"- **Critical is not used**: no existing CTS rule supports calling a granary critical from this evidence.\n\n"
            "The status never says a crop has failed. It says where to look first. The satellite check applies only to the latest year; "
            "earlier years use yield and satellite coverage only.",
            unsafe_allow_html=True)

    # the rule glossary, generated from the same rules table Page 4 applies (never a second definition source)
    from . import bridge as _bridge
    irules = getattr(D, "irules", None)
    if irules is not None and len(irules):
        _bridge.render_rule_glossary(irules)


def _render_followup_summary(t, fs):
    """Three grouped status cards from the existing review results — no new status, no recalculation.
    Colour (top border + label colour) carries the status; no symbol characters."""
    why_text = {
        "review": f"Yield is at least {Z_FLAG} SD below the granary's own average, or the latest satellite check says the crop is behind. Look here first.",
        "data": "The evidence needs confirming before judging: a large yield jump, shared figures, few clear images, or an 'ahead' reading.",
        "routine": "Nothing in the current evidence calls for extra attention. Keep the normal monitoring round."}
    groups = []
    for level in LEVEL_ORDER:
        c = STATUS[LEVEL_KIND[level]]
        groups.append((level, c["label"], c["border"], c["bg"], c["fg"], why_text[level]))
    cols = st.columns(3)
    for col, (level, label, colour, bg, fg, why) in zip(cols, groups):
        sub = t[t.Level.eq(level)]
        names = ", ".join(sub.Granary) if len(sub) else "none"
        col.markdown(f'<div style="background:#FFFFFF;border:1px solid #C8D4BC;border-top:4px solid {colour};'
                     f'border-radius:10px;padding:14px 16px;height:100%;margin-bottom:10px;">'
                     f'<div style="font-size:12px;font-weight:700;"><span style="background:{bg};color:{fg};'
                     f'border:1px solid {colour};border-radius:999px;padding:1px 9px;">{html.escape(label)}</span>'
                     f'&nbsp;· {len(sub)}</div>'
                     f'<div style="font-size:12.5px;color:#2B3A31;margin-top:10px;">{html.escape(names)}</div>'
                     f'<div style="font-size:12px;color:#6B7280;margin-top:10px;line-height:1.5;">{html.escape(why)}</div></div>',
                     unsafe_allow_html=True)


def _render_followup_entry_point(D, t):
    """The bridge from the Follow-Up Summary to Page 4 (Officer Review and Action): a concise line of REAL
    counts from the existing decision tracker, plus one button that navigates using the existing Page 4
    routing (open_granary(g, 3)). No new workflow, no fabricated statistics — counts are 0 when the
    tracker is empty, and that is stated plainly."""
    from . import tracker as _tracker
    try:
        cur = _tracker.current(_tracker.load(D.DATA_DIR))
    except Exception:
        cur = pd.DataFrame()
    n_open = 0
    n_done = 0
    if cur is not None and len(cur) and "status" in cur.columns and "key" in cur.columns:
        items = cur[cur.key != _tracker.OVERALL]
        if len(items):
            n_done = int(items.status.isin(["Done", "Dropped"]).sum())
            n_open = int(len(items) - n_done)
    if n_open or n_done:
        counts_txt = (f"Recorded follow-ups in the decision tracker: **{n_open} outstanding**"
                      + (f", {n_done} completed" if n_done else "") + ".")
    else:
        counts_txt = "No follow-up decisions have been recorded in the decision tracker yet."
    left, right = st.columns([3, 1], vertical_alignment="center")
    left.markdown(
        counts_txt + " Page 4 (Officer Review and Action) is where suggested actions are verified, decided "
        "and recorded — this summary is the overview and entry point.",
        unsafe_allow_html=False)
    def _deep_link(g_, page_):
        # PM-4: arriving via 'Go to Follow-up Review' opens the decision-log section on Page 4
        # directly instead of leaving it behind the 'Open the decision log…' button
        st.session_state["advisory_auto_open"] = True
        open_granary(g_, page_)
    right.button("Go to Follow-up Review", key="ov_to_p4", type="primary", width="stretch",
                 on_click=_deep_link, args=(st.session_state.get("granary", t.Granary.iloc[0]), 3))


def _render_master_detail(D, t, g, year):
    """The detail preview for the selected granary: status, figures, triggering rule and the full suggested
    intervention — never truncated. Reuses the existing screening reasons and intervention rules."""
    from . import bridge
    if g not in set(t.Granary):
        st.info("Select a granary in the table to see its details.")
        return
    r = t[t.Granary == g].iloc[0]
    mean = float(D.MEAN_YIELD[g]) if g in D.MEAN_YIELD.index else np.nan
    with st.container(border=True):
        e = html.escape
        st.markdown(f'<div style="font-size:19px;font-weight:800;color:#0F1F3D;">{e(g)}</div>'
                    f'<div style="font-size:13px;color:#64748B;margin-bottom:6px;">{e(r.State)} · Reference Year {year}</div>'
                    f'{badge(LEVEL_KIND[r.Level], SIMPLE_STATUS[r.Level])}', unsafe_allow_html=True)

        # KPI cards: amber only under the existing screening rule; above/below is just the sign
        pct_ = None if pd.isna(r.Yield) or np.isnan(mean) or mean == 0 else (r.Yield / mean - 1) * 100
        flagged = pd.notna(r.Yield_z) and r.Yield_z <= -Z_FLAG
        bg, ink = ("#FFF3E0", "#B45309") if flagged else ("#F8F9FA", "#0F1F3D")
        side = "" if pct_ is None else "Above Average" if pct_ > 0 else "Below Average" if pct_ < 0 else "Equal to Average"
        y0, y1 = int(D.yh.Year.min()), int(D.yh.Year.max())

        def _kpi(label, value, tip="", back="#F8F9FA", colour="#0F1F3D", sub=""):
            info = f' <span title="{e(tip)}" style="cursor:help;">ⓘ</span>' if tip else ""
            return (f'<div style="flex:1;min-width:110px;background:{back};border:1px solid #E2E8F0;border-radius:8px;padding:10px 12px;">'
                    f'<div style="font-size:12px;color:#64748B;">{label}{info}</div>'
                    f'<div style="font-size:20px;font-weight:800;color:{colour};">{value}</div>'
                    f'<div style="font-size:12px;color:{colour};">{sub}</div></div>')

        st.markdown('<div style="display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 6px 0;">'
                    + _kpi(f"Yield {year}", "n/a" if pd.isna(r.Yield) else f"{r.Yield:,.0f} kg/ha")
                    + _kpi("Own Average", "n/a" if np.isnan(mean) else f"{mean:,.0f} kg/ha", f"Average of reported years, {y0}–{y1}")
                    + _kpi("Change vs Usual", "n/a" if pct_ is None else f"{pct_:+.1f}%",
                           f"This year against the own average. Amber when at least {Z_FLAG} SD below it.", bg, ink, side)
                    + '</div>', unsafe_allow_html=True)

        if r.Reasons:
            st.markdown("**Triggering review rules:**")
            lines = []
            for x in r.Reasons:
                if x[1] == "yield_low":
                    lines.append(f"- **Yield deficit detected:** Reported yield of **{r.Yield:,.0f} kg/ha** is noticeably below its "
                                 f"usual historical range, the {y0}–{y1} average (**{mean:,.0f} kg/ha**).")
                elif x[1] == "crop_ahead":
                    lines.append("- **Vegetation anomaly:** The latest satellite check says crop greenness is ahead of expected "
                                 "conditions, requiring verification.")
                else:
                    lines.append(f"- **{SHORT_NEXT[x[1]]}:** {x[2]}")
            st.markdown("\n".join(lines))
        else:
            st.caption("No review rule triggered; the granary is in normal monitoring.")

        case = bridge.build_case(D, g)
        acts = bridge.interventions(case, D.irules)
        if acts:
            st.markdown("**Suggested interventions & actions:**")
            ph = (case.get("ctx") or {}).get("ph")
            shown = {
                "R07": ("Refresh satellite extraction", "to cover the latest available season before acting on this granary."),
                "R12": ("Do not allocate extra resources", "on this alert alone; combine with field reports first."),
                "R03": ("Confirm planting dates and varieties", "with the granary office before reading early greenness as good news."),
                "R19": ("Plan topsoil testing", "before the next land preparation"
                        + (f" (topsoil pH ~{ph:.1f})" if ph is not None else "") + " and review liming and potassium."),
            }
            tag = ('<span style="display:inline-block;background:#EEF2F7;color:#475569;border-radius:999px;'
                   'padding:2px 10px;margin:6px 6px 0 0;font-size:12px;">')
            for a in acts:
                lead, rest = shown.get(a[4], (ACTION_LEAD.get(a[4], "Recommended action") + ":", str(a[0])))
                st.markdown(f'<div style="border:1px solid #E2E8F0;padding:12px;border-radius:6px;margin-bottom:8px;background:#FFFFFF;">'
                            f'<div style="font-size:13.5px;color:#1E293B;"><b>{e(lead)}</b> {e(rest)}</div>'
                            f'{tag}Owner: {e(str(a[1]))}</span>{tag}Timeline: {e(str(a[2]))}</span></div>', unsafe_allow_html=True)
            st.caption("Draft rules — not yet approved by KPKM; confirm the field condition first.")
        else:
            st.caption("No intervention rule is triggered by the current evidence.")
        st.markdown('<style>.st-key-ov_go button {background-color:#10B981 !important;border-color:#10B981 !important;'
                    'border-radius:6px !important;} .st-key-ov_go button * {color:#FFFFFF !important;}</style>', unsafe_allow_html=True)
        st.button(f"Investigate {g} →", key="ov_go", type="primary", width="stretch", on_click=open_granary, args=(g, 0))


# ------------------------------------------------------------------------------------------------------------ LEVEL 2
def _go_national_overview():
    """Route back to the shared public National Overview (kept as a function so both in-page
    buttons and the banner can use it — one definition, one meaning)."""
    import streamlit as st
    st.session_state["nav_mode"] = "Overview · National Yield & Health"
    st.session_state["scroll_top"] = True
    st.rerun()


def render_granary_banner(D, page_note=None):
    """Always tells the user which granary they are investigating, and offers the way back to the overview."""
    g = st.session_state["granary"]
    year = ref_year(D)
    t = assess(D, year)
    r = t[t.Granary == g].iloc[0]
    # PM-5: the model the pages will serve (approved transfer model or local baseline) is part of
    # the banner, so the manager knows the evidence basis BEFORE the scenario page reveals it
    eff = gov.effective(g, gov.load())
    model_note = ("forecast served: approved transfer model" if eff["serves_transfer"]
                  else "forecast served: local baseline (no approved transfer model)")
    left, right = st.columns([5, 1.4], vertical_alignment="center")
    left.markdown(f'<div class="acts-where">Investigating: <b>{html.escape(g)}</b> · {html.escape(r.State)} · Reference year <b>{year}</b> &nbsp; '
                  f'{badge(LEVEL_KIND[r.Level], LEVEL_NAME[r.Level])} &nbsp; <span style="opacity:.8;font-size:12.5px;">{model_note}</span>'
                  + (f'<span style="opacity:.8;font-size:12.5px;"> &nbsp; {html.escape(page_note)}</span>' if page_note else "") + '</div>', unsafe_allow_html=True)
    c_back, c_nat = right.columns(2)
    c_back.button("← All-granary overview", key=f"back_ov_{st.session_state.get('kpkm_page_idx')}", on_click=go_overview, width="stretch")
    c_nat.button("← National Overview", key=f"back_nat_{st.session_state.get('kpkm_page_idx')}", on_click=_go_national_overview, width="stretch")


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
                    f"limited below {OPTICAL_MIN:.0%}", delta_color="off", delta_arrow="off",
                    help="Clear-sky coverage is a yearly aggregate: the share of the year's 10-day satellite windows that were free of heavy cloud. It says the satellite could SEE the fields often in the reference year — it is not proof that a dated, usable NDVI reading exists.")
        fig = _coverage_chart(D, g, year)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", key="prof_cov")
            st.caption(f"Bars = share of clear-sky satellite windows each year (amber = limited). Dotted line = {OPTICAL_MIN:.0%}; below it, greenness readings are less reliable. Outlined bar = reference year.")
        st.markdown("**3 · Vegetation / field-condition indicators**")
        if not has(r.Crop):
            st.markdown(f"Crop-condition check: **not available for {year}**. The satellite check on file describes one snapshot near the end of {D.LAST_YEAR}; it is not applied to other years.")
        else:
            when = f"as of {r.Crop_date}" if has(r.Crop_date) else "(observation date not recorded — treat with caution)"
            st.markdown(f"Crop-condition check: **{CROP_TEXT.get(r.Crop, r.Crop)}** ({when})."
                        + ("" if has(r.Crop_date) else " The status exists in the source record, but without its observation date it cannot be confirmed as current."))
        if pd.notna(r.NDVI):
            st.markdown(f"Latest NDVI: **{r.NDVI:.2f}**. {explain.term('NDVI')} Compare with earlier observations for the same crop stage before judging.")
        else:
            st.markdown("Latest NDVI: **not available** for this granary (no reading on file). This is missing data, not a low reading.")
        st.caption(f"NDVI history on this page comes from ANNUAL peak-greenness composites ({g}'s best greenness per year), which always exist for the panel years. "
                   "The dated field-level observation above is a different, more recent data product; it is missing here, so no current crop-condition conclusion is drawn from the history.")

    st.markdown("**4 · What CTS found, why it matters, and what to consider**")
    st.caption("The findings summarised at the top of this page, with what they mean and what to do next. "
               "The wording is the same; it is repeated here so the four-part investigation reads as a whole.")
    if r.Reasons:
        for x in r.Reasons:
            with st.container(border=True):
                st.markdown(f'{badge("review" if x[0] == "review" else "nodata", SIMPLE_STATUS["review" if x[0] == "review" else "data"])} &nbsp; **{html.escape(x[2])}**', unsafe_allow_html=True)
                st.caption(f"**Why it matters:** {x[3]}")
                st.caption(f"**Consider next:** {x[4]}")
    else:
        st.success(f"Nothing in the current evidence for {g} calls for extra attention in {year}. Keep the normal monitoring round.")
    st.caption(f"Forecast source for this granary: **{r.Forecast_source}**. Full rule-based action list, evidence and decision log: Page 4.")
    st.button("See suggested actions for this granary (Page 4) →", key="prof_to_p4", on_click=open_granary, args=(g, 3))
