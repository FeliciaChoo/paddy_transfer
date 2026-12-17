"""Component 1 · Overview: Big-to-Small-Picture National Paddy Yield & Crop Health Overview.

Layout progression (Macro -> Meso -> Micro):
  1. Macro: 5 equal-height national KPIs (#E7ECE0 sage cards) + Key Takeaway banner + compact freshness strip.
  2. Meso (Drivers): Why Did Yield Change? Standardised (SD) weather & crop greenness trends across all granaries.
  3. Meso (Comparison): Interactive Granary Spotlight selector, Multi-Year Yield Trajectories,
     Year-Selectable Granary Ranking (All-Year Avg or 2017..latest), and Visual Snapshot Table.
  4. Micro: Equal-height Workspace Launch Cards for KPKM Programme Manager and Model Validator & Data Steward.
"""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import store, tab_reliability
from .about_config import APP_NAME, CLOSING, PACE_ROWS, RESEARCH, RESEARCH_PROBLEM, SCOPE_ROWS, TAGLINE


def _card(col, icon, title, body, where):
    with col.container(border=True):
        st.markdown(f"#### {icon} {title}")
        st.write(body)
        st.caption(where)


def _load_automl_summary() -> dict:
    """Load results/automl_granary_summary.json if available so Overview displays live ΔNT & winning regimes."""
    p = Path("results/automl_granary_summary.json")
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw.get("granaries", raw)
    except Exception:
        pass
    return {}


# Year-by-year national indicators, loaded once: the panel CSV is the source for rainfall, temperature, EVI and NDVI;
# vegetation indices are masked to their physical [0, 1] range so corrupted pixels never reach a chart (missing, not zero).
@st.cache_data(show_spinner=False)
def _panel_indicators():
    p = Path("malaysia_granary_annual_by_granary.csv")
    if not p.exists():
        return None
    src = pd.read_csv(p)
    ycol = "Yield_kg_ha" if "Yield_kg_ha" in src.columns else "Target_Yield"
    out = pd.DataFrame({"District": src.District, "Year": src.Year, "Yield_kg_ha": src[ycol]})
    for col, out_col in [("Annual_Rain_mm", "Rain_mm"), ("Mean_Temp_C", "Mean_Temp_C"),
                         ("Peak_EVI", "EVI_mean"), ("Peak_NDVI", "NDVI_mean")]:
        if col in src.columns:
            v = pd.to_numeric(src[col], errors="coerce")
            if out_col in ("EVI_mean", "NDVI_mean"):
                v = v.where(v.between(0, 1))          # out-of-range values are treated as missing, never drawn or averaged
            out[out_col] = v
    return out if "Year" in out.columns else None


INDICATOR_META = {
    "Yield_kg_ha": dict(label="Reported Yield", unit=" kg/ha", fmt="{:,.0f}", kind="cont", low="lower yield", high="higher yield",
                        meaning="The reported annual yield of each granary, averaged only for national comparison."),
    "Rain_mm": dict(label="Seasonal Rainfall", unit=" mm", fmt="{:,.0f}", kind="cont", low="drier", high="wetter",
                    meaning="Total seasonal rainfall for the granary year. From the annual panel; a few granary-years are missing."),
    "Mean_Temp_C": dict(label="Mean Temperature", unit=" °C", fmt="{:.1f}", kind="cont", low="cooler", high="warmer",
                        meaning="Average temperature over the granary year. From the annual panel."),
    "EVI_mean": dict(label="Crop Greenness (EVI)", unit="", fmt="{:.2f}", kind="cont", low="less green", high="more green",
                     meaning="Peak growing-season greenness measured by the EVI satellite index. Values outside the physical 0–1 range are treated as missing, not zero."),
    "NDVI_mean": dict(label="Crop Greenness (NDVI)", unit="", fmt="{:.2f}", kind="cont", low="less green", high="more green",
                      meaning="Peak growing-season greenness measured by the NDVI satellite index. Values outside the physical 0–1 range are treated as missing, not zero."),
}


def _z_series(src: pd.DataFrame, col: str):
    """Yearly national mean of one column, as a z-score (SD units) around its own mean; None if it cannot be computed."""
    yr_mean = src.groupby("Year")[col].mean().dropna()
    if len(yr_mean) < 3 or float(yr_mean.std(ddof=0)) <= 1e-9:
        return None
    return (yr_mean - yr_mean.mean()) / yr_mean.std(ddof=0)


def _explain_yield_change(series_list, src):
    """The evidence breakdown under the 'Why Did Yield Change?' graph. PRIMARY scope: the complete data period
    (2017-2025). Five parts: What happened -> Where it came from -> Environmental associations -> What managers
    should know -> a small supplementary latest-year highlight. DSS/model information is intentionally NOT shown
    here (it belongs to the Model Validation workspace). Everything is recomputed from `src` at render time."""
    by_label = {label: z for label, z, _c, _w in series_list}
    zy = by_label.get("Reported Yield (kg/ha)")
    if zy is None or len(zy) < 2 or src is None:
        return None
    ycol = "Yield_kg_ha" if "Yield_kg_ha" in src.columns else None
    if ycol is None:
        return None

    my = src.groupby("Year")[ycol].mean().dropna()
    first_year, last_year = int(my.index[0]), int(my.index[-1])
    n_g = int(src[src.Year == last_year].District.nunique())
    yrs = f"{first_year}–{last_year}"

    def _granary_series(g):
        return src[src.District == g].set_index("Year")[ycol].dropna()

    # ------------------------------------------------ 1. WHAT HAPPENED — the full-period national trend
    y_first, y_last = float(my.iloc[0]), float(my.iloc[-1])
    period_chg = y_last - y_first
    period_pct = (y_last / y_first - 1) * 100 if y_first else np.nan
    yoy = my.diff().dropna()
    ups_d = yoy[yoy > 0]
    downs_d = yoy[yoy < 0]
    # direction over the whole period: overall + the in-between swings
    if period_chg > 0:
        overall = "Increased"
    elif period_chg < 0:
        overall = "Decreased"
    else:
        overall = "Unchanged"
    shape = "fluctuated" if (ups_d.max() > abs(period_chg) * 0.5 and downs_d.min() < -abs(period_chg) * 0.5) else "moved mostly one way"
    best_y = int(yoy.idxmax()); worst_y = int(yoy.idxmin())
    what = {
        "period": yrs, "direction": overall, "shape": shape,
        "period_chg": period_chg, "period_pct": period_pct,
        "n_granaries": n_g, "n_years": int(len(my)), "n_obs": int(len(src)),
        "annual": [(int(y), float(v)) for y, v in my.items()],
        "yoy": [(int(y), float(v)) for y, v in yoy.items()],
        "best_year": (best_y, float(yoy.max())), "worst_year": (worst_y, float(yoy.min())),
    }

    # ------------------------------------------------ 2. WHERE IT CAME FROM — full-period granary contributions
    # national mean = sum of the 9 granary yields / 9, so each granary's contribution to the 2017->last change is
    # (y_g,last - y_g,first) / 9; contributions sum exactly to the national change.
    base = src[src.Year == first_year].set_index("District")[ycol]
    cur = src[src.Year == last_year].set_index("District")[ycol]
    contribs = []
    for g in cur.index:
        if g in base.index and pd.notna(cur[g]) and pd.notna(base[g]):
            own = float(cur[g] - base[g])
            contribs.append({"granary": g, "contrib": own / n_g, "own": own,
                             "pct": float((cur[g] / base[g] - 1) * 100) if base[g] else np.nan,
                             "series": _granary_series(g)})
    contribs.sort(key=lambda c: -c["contrib"])
    # granary-level notable single-year moves across the WHOLE period
    g_yoy = []
    for g in cur.index:
        s = _granary_series(g).sort_index()
        for y, v in s.diff().dropna().items():
            g_yoy.append((int(y), g, float(v)))
    g_yoy.sort(key=lambda t: -abs(t[2]))
    where = {"contribs": contribs, "national_chg": period_chg, "n": n_g,
             "big_moves": g_yoy[:4], "yrs": yrs}

    # ------------------------------------------------ 3. ENVIRONMENTAL ASSOCIATIONS — full period
    # Main view: simple relationship wording only. The statistical detail (r, n observations, coverage) moves to
    # a 'View Statistical Details' expander rendered below the cards.
    ind_cards = []
    for label, plain, col, unit, fmt in [("Seasonal Rainfall", "Rainfall", "Rain_mm", " mm", "{:,.0f}"),
                                         ("Mean Temperature", "Temperature", "Mean_Temp_C", " °C", "{:.1f}"),
                                         ("Crop Greenness (EVI)", "Greenness (EVI)", "EVI_mean", "", "{:.2f}"),
                                         ("Crop Greenness (NDVI)", "Greenness (NDVI)", "NDVI_mean", "", "{:.2f}")]:
        if col not in src.columns:
            ind_cards.append({"name": plain, "direction": "No data", "value": None, "chg": None,
                              "relation": "No data", "stat": None, "n_years": 0,
                              "reading": "No data available for this indicator.", "annual": []})
            continue
        m = src.groupby("Year")[col].mean().dropna()
        pair = pd.concat([my, m], axis=1).dropna()
        r = float(np.corrcoef(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1]) if len(pair) >= 3 else np.nan
        # simple wording for the main view (the exact requested phrasing)
        if np.isnan(r) or abs(r) < 0.3:
            simple_rel = "No clear relationship with yield"
        elif r > 0:
            simple_rel = "Positive relationship with yield"
        else:
            simple_rel = "Negative relationship with yield"
        v_first, v_last = float(m.iloc[0]), float(m.iloc[-1])
        chg_v = v_last - v_first
        dirn = ("Increased ▲" if chg_v > 0 else "Decreased ▼") if abs(chg_v) > 1e-9 else "Flat ●"
        n_missing = int(src[col].isna().sum())
        cov = f"{len(m)} of 9 years" if len(m) < 9 else "all 9 years"
        cov_note = f"{n_missing} granary-year value(s) missing → shown as missing, not zero" if n_missing else ""
        if plain == "Rainfall":
            reading = (f"{'Drier' if chg_v < 0 else 'Wetter'} overall than {first_year}; "
                       + ("rainier years often came with higher yield" if (not np.isnan(r) and r > 0) else
                          "rainier years often came with lower yield" if not np.isnan(r) else "no clear yield pattern"))
        elif plain == "Temperature":
            reading = (f"{'Warmer' if chg_v > 0 else 'Cooler'} overall than {first_year}; "
                       + ("warmer years often came with lower yield" if (not np.isnan(r) and r < 0) else
                          "warmer years often came with higher yield" if not np.isnan(r) else "no clear yield pattern"))
        else:
            reading = "Satellite crop greenness; the two greenness indices can disagree — check the note below."
        ind_cards.append({"name": plain, "direction": dirn, "value": f"{fmt.format(v_last)}{unit}",
                          "chg": chg_v, "relation": simple_rel,
                          "stat": ({"r": r, "n": int(len(pair))} if not np.isnan(r) else None),
                          "reading": reading, "annual": [(int(y), float(v)) for y, v in m.items()],
                          "n_years": len(m), "coverage": cov, "cov_note": cov_note})

    # ------------------------------------------------ 4. WHAT MANAGERS SHOULD KNOW
    # Short, plain bullets: no repeated statistics (they are already on the cards/charts above).
    know = {
        "established": [
            f"National average yield {'decreased' if period_chg < 0 else 'increased'} {abs(period_chg):,.0f} kg/ha ({yrs}).",
            f"Yield trends varied across the {n_g} granaries.",
            "Weather and satellite crop-greenness data were recorded.",
        ],
        "suggested": [
            "Rainfall tended to move in the same direction as yield.",
            "Higher temperatures tended to occur alongside lower yields.",
            "Satellite greenness indicators showed mixed patterns.",
        ],
        "unknown": [
            "Weather data alone cannot explain yield changes.",
            "The effects of farming practices remain unclear.",
            "More farm-level information is needed.",
        ],
    }

    # ------------------------------------------------ 5. LATEST-YEAR HIGHLIGHT — supplementary only
    prev_year = last_year - 1
    latest_chg = float(yoy.loc[last_year]) if last_year in yoy.index else np.nan
    cur2 = src[src.Year == last_year].set_index("District")[ycol]
    prv2 = src[src.Year == prev_year].set_index("District")[ycol]
    latest_contribs = []
    for g in cur2.index:
        if g in prv2.index and pd.notna(cur2[g]) and pd.notna(prv2[g]):
            own = float(cur2[g] - prv2[g])
            pct = float((cur2[g] / prv2[g] - 1) * 100) if prv2[g] else np.nan
            latest_contribs.append({"granary": g, "contrib": own / n_g, "own": own, "pct": pct,
                                    "requires_verification": abs(pct) >= 20 if not np.isnan(pct) else False})
    latest_contribs.sort(key=lambda c: -c["contrib"])
    latest = {"year": last_year, "prev": prev_year, "chg": latest_chg, "contribs": latest_contribs[:3],
              "levels": {c["name"]: c["value"] for c in ind_cards}}
    return {"what": what, "where": where, "indicators": ind_cards, "know": know, "latest": latest,
            "meta": {"years": yrs, "first": first_year, "last": last_year, "n": n_g}}



def _render_national_anomaly_chart(df: pd.DataFrame):
    """Tier 2 (Meso Drivers): Standardised (Z-score SD) national climate & canopy anomaly chart, with a data-driven explanation underneath."""
    st.markdown("### Why Did Yield Change? Weather vs. Crop Greenness Trends")
    st.caption(
        "Each line shows how far above or below normal (in Standard Deviation units, SD) national rainfall, temperature, "
        "satellite greenness, and yield moved each year. Zero (0 SD) is the 2017–latest average."
    )

    panel = _panel_indicators()
    if panel is not None:
        src = panel
    else:
        src = df.copy() if "Year" in df.columns else None
    if src is None or "Year" not in src.columns:
        return

    candidate_cols = [
        ("Yield_kg_ha", "Reported Yield (kg/ha)", "#0B2117", 3.5),
        ("Rain_mm", "Seasonal Rainfall", "#1f6fb2", 2.0),
        ("Temp_C", "Mean Temperature", "#c62828", 2.0),
        ("EVI_mean", "Crop Greenness (EVI)", "#8bc34a", 2.2),      # light green: distinct from NDVI
        ("NDVI_mean", "Crop Greenness (NDVI)", "#00695c", 2.2),    # deep teal-green: distinct from EVI
        ("LSWI_mean", "Surface Water (LSWI)", "#00838f", 1.8),
        ("Soil_Moisture", "Soil Moisture", "#6a1b9a", 1.8),
    ]

    lower_map = {c.lower(): c for c in src.columns}
    series_list = []
    seen_labels = set()
    for col_hint, label, color, width in candidate_cols:
        matched = lower_map.get(col_hint.lower())
        if matched is None:
            for c in src.columns:
                if col_hint.split("_")[0].lower() in c.lower() and pd.api.types.is_numeric_dtype(src[c]):
                    matched = c
                    break
        if matched and label not in seen_labels:
            yr_mean = src.groupby("Year")[matched].mean().dropna()
            if len(yr_mean) >= 3 and float(yr_mean.std(ddof=0)) > 1e-9:
                z = (yr_mean - yr_mean.mean()) / yr_mean.std(ddof=0)
                series_list.append((label, z, color, width))
                seen_labels.add(label)

    if len(series_list) < 2:
        st.info("Annual weather and satellite anomaly trends will display automatically once multi-year climate columns are loaded.")
        return

    fig = go.Figure()
    fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8", line_width=1.2, annotation_text="Historical Average (0 SD)")
    for label, z, color, width in series_list:
        fig.add_scatter(
            x=z.index,
            y=z.values,
            mode="lines+markers",
            name=label,
            line=dict(color=color, width=width),
            marker=dict(size=8 if width > 2.5 else 5),
            hovertemplate="%{x}: %{y:+.2f} SD<extra>" + label + "</extra>",
        )
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=15, b=10),
        yaxis_title="Deviation from Normal (SD)",
        xaxis=dict(dtick=1),
        legend=dict(orientation="h", y=-0.25),
        plot_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig, width="stretch", key="ov_national_sd_chart")

    explanation = _explain_yield_change(series_list, src)
    if explanation:
        _render_explanation(explanation)


def _render_explanation(ex):
    """The five-part evidence breakdown under the graph, full-period primary:
    What happened -> Where it came from -> Environmental associations -> What managers should know ->
    latest-year highlight (supplementary). Compact cards, ranked rows, bars. No DSS/model content here."""
    import html as _html

    e = lambda s: _html.escape(str(s))  # noqa: E731
    meta = ex["meta"]

    # ---------------------------------------------------------------- 1. WHAT HAPPENED — KPIs + annual trend
    w = ex["what"]
    pos = w["period_chg"] > 0
    k = st.columns(4)
    k[0].metric(f"Yield {w['period']}", f"{w['period_chg']:+,.0f} kg/ha", f"{w['period_pct']:+.1f}% · {w['direction']}",
                delta_color="inverse" if not pos else "normal",
                help=f"National average yield change from {meta['first']} to {meta['last']}.")
    k[1].metric("Granaries · observations", f"{w['n_granaries']} · {w['n_obs']}", f"{w['n_years']} seasons", delta_color="off",
                help="Every granary with reported yield; the national figure is their mean.")
    k[2].metric("Largest annual rise", f"{w['best_year'][1]:+,.0f} kg/ha", f"in {w['best_year'][0]}", delta_color="off",
                help=f"The year-to-year national change in {w['best_year'][0]}.")
    k[3].metric("Largest annual fall", f"{w['worst_year'][1]:+,.0f} kg/ha", f"in {w['worst_year'][0]}", delta_color="off",
                help=f"The year-to-year national change in {w['worst_year'][0]}.")
    # the nine annual values as a compact bar strip (green up / red down on the previous year)
    st.markdown(f"**National yield, year by year ({w['period']})** "
                f"<span style='color:#6B7280;font-weight:400;font-size:12.5px;'>how the national average moved each season</span>",
                unsafe_allow_html=True)
    cells = ""
    for y, v in w["yoy"]:
        colour = "#15803D" if v > 0 else ("#B91C1C" if v < 0 else "#9CA3AF")
        cells += (f"<div style='flex:1;min-width:0;text-align:center;'>"
                  f"<div style='font-size:10.5px;color:#6B7280;'>{y}</div>"
                  f"<div style='height:34px;display:flex;align-items:flex-end;justify-content:center;'>"
                  f"<div style='background:{colour};width:70%;height:{min(abs(v) / 340 * 34 + 4, 34):.0f}px;border-radius:3px 3px 0 0;'></div></div>"
                  f"<div style='font-size:10.5px;font-weight:700;color:{colour};'>{v:+,.0f}</div></div>")
    base_row = "".join(f"<div style='flex:1;min-width:0;text-align:center;font-size:9.5px;color:#9CA3AF;'>{v:,.0f}</div>" for _y, v in w["annual"])
    st.markdown(f"<div style='background:#FFFFFF;border:1px solid #C8D4BC;border-radius:10px;padding:8px 12px;margin:2px 0 4px 0;'>"
                f"<div style='display:flex;gap:2px;align-items:flex-start;'>{cells}</div>"
                f"<div style='display:flex;gap:2px;border-top:1px dashed #E2E8DC;margin-top:2px;padding-top:2px;'>{base_row}</div>"
                f"<div style='font-size:11px;color:#6B7280;margin-top:3px;line-height:1.4;'>"
                f"Each bar shows how much the national average yield rose (green) or fell (red) compared with the year before — "
                f"the taller the bar, the bigger the change. The dotted line underneath gives the national average yield "
                f"(kg/ha) for that year, so you can see the level the changes moved around.</div></div>",
                unsafe_allow_html=True)

    # ---------------------------------------------------------------- 2. WHERE IT CAME FROM — full-period contributions
    wh = ex["where"]
    st.markdown(f"**Where did the {meta['years']} change come from?** "
                f"<span style='color:#6B7280;font-weight:400;font-size:12.5px;'>each granary's share of the national "
                f"{wh['national_chg']:+,.0f} kg/ha change</span>",
                unsafe_allow_html=True)

    def _contrib_row(c, colour, icon):
        pct_width = min(abs(c["contrib"]) / max(abs(wh["national_chg"]), 1) * 100, 100) if wh["national_chg"] else 0
        bar = (f"<div style='background:{colour};height:9px;border-radius:5px;width:{pct_width:.0f}%;min-width:2px;'></div>"
               f"<div style='background:#E5E7EB;height:9px;border-radius:5px;width:{100 - pct_width:.0f}%;'></div>")
        return (f"<div style='display:flex;align-items:center;gap:10px;margin:2px 0;font-size:13px;color:#2B3A31;'>"
                f"<span style='width:175px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'>{icon} {e(c['granary'])}</span>"
                f"<div style='flex:1;display:flex;'>{bar}</div>"
                f"<span style='width:105px;text-align:right;font-weight:700;color:{colour};'>{c['contrib']:+,.1f} to national</span>"
                f"<span style='width:95px;text-align:right;color:#2B3A31;'>{c['own']:+,.0f} kg/ha own</span>"
                f"<span style='width:62px;text-align:right;color:#6B7280;'>{c['pct']:+.1f}%</span></div>")

    rows_html = "".join(_contrib_row(c, "#15803D", "&#9650;") for c in wh["contribs"] if c["contrib"] > 0)
    rows_html += "".join(_contrib_row(c, "#B91C1C", "&#9660;") for c in wh["contribs"] if c["contrib"] < 0)
    st.markdown(f"<div style='background:#FFFFFF;border:1px solid #C8D4BC;border-radius:10px;padding:8px 12px;margin:2px 0 4px 0;'>"
                f"{rows_html}</div>", unsafe_allow_html=True)
    st.caption("Left: the granary's share of the national change · middle: the granary's own yield change · "
               "right: its own % change (context, not the ranking basis). Shares add up to the national change.")

    # ---------------------------------------------------------------- 3. ENVIRONMENTAL ASSOCIATIONS
    st.markdown("**What environmental factors were associated?** "
                "<span style='color:#6B7280;font-weight:400;font-size:12.5px;'>how conditions moved with national yield over "
                f"{meta['years']} — not causes</span>", unsafe_allow_html=True)
    cols = st.columns(4)
    for col, c in zip(cols, ex["indicators"]):
        dir_colour = "#6B7280" if c["direction"] == "No data" else ("#15803D" if "Increased" in c["direction"] else ("#B91C1C" if "Decreased" in c["direction"] else "#4B5563"))
        spark = ""
        if c.get("annual"):
            vals = [v for _y, v in c["annual"]]
            lo, hi = min(vals), max(vals)
            rng = (hi - lo) or 1.0
            for v in vals:
                h = 6 + (v - lo) / rng * 16
                spark += f"<div style='background:{dir_colour};opacity:.65;width:6px;height:{h:.0f}px;margin:0 1.5px;border-radius:2px;'></div>"
        body = (f"<div style='background:#FFFFFF;border:1px solid #C8D4BC;border-radius:10px;padding:8px 10px;height:100%;'>"
                f"<div style='font-weight:700;font-size:13.5px;color:#0B2117;margin-bottom:2px;'>{e(c['name'])}</div>"
                f"<div style='font-size:12.5px;font-weight:700;color:{dir_colour};margin-bottom:2px;'>{e(c['direction'])}"
                + (f" &nbsp;<span style='color:#2B3A31;font-weight:400;'>{e(c['value'])} in {meta['last']}</span>" if c.get("value") else "") + "</div>"
                + (f"<div style='display:flex;align-items:flex-end;height:24px;margin:1px 0 2px 0;'>{spark}</div>" if spark else "")
                + f"<div style='font-size:12.5px;color:#2B3A31;margin-bottom:2px;'>{e(c['relation'])}</div>"
                f"<div style='font-size:12.5px;color:#43544B;line-height:1.4;'>{e(c['reading'])}</div></div>")
        col.markdown(body, unsafe_allow_html=True)
    evi = next((c for c in ex["indicators"] if c["name"] == "Greenness (EVI)"), None)
    ndvi = next((c for c in ex["indicators"] if c["name"] == "Greenness (NDVI)"), None)
    if evi and ndvi and evi.get("chg") is not None and ndvi.get("chg") is not None and np.sign(evi["chg"]) != np.sign(ndvi["chg"]) and (abs(evi["chg"]) > 1e-9 or abs(ndvi["chg"]) > 1e-9):
        st.caption("EVI and NDVI point in different directions over the period. Both measure satellite-observed greenness but "
                   "respond differently to canopy conditions — neither is definitive evidence of crop performance. "
                   "Check the underlying satellite observations before drawing conclusions.")
    # statistical details live here, out of the main view
    with st.expander("View Statistical Details", expanded=False):
        stat_rows = "".join(
            f"<tr><td style='padding:3px 8px;font-weight:600;'>{e(c['name'])}</td>"
            + (f"<td style='padding:3px 8px;'>r = {c['stat']['r']:+.2f}</td><td style='padding:3px 8px;'>{c['stat']['n']} annual observations</td>"
               if c.get("stat") else
               "<td style='padding:3px 8px;color:#6B7280;'>not computable</td><td style='padding:3px 8px;color:#6B7280;'>—</td>")
            + (f"<td style='padding:3px 8px;color:#6B7280;font-size:12px;'>{e(c['cov_note'])}</td></tr>" if c.get("cov_note") else
               "<td style='padding:3px 8px;'></td></tr>")
            for c in ex["indicators"])
        st.markdown(f"""
            <table style="border-collapse:collapse;font-size:13px;color:#2B3A31;">
              <tr style="border-bottom:1px solid #E2E8DC;color:#6B7280;font-size:12px;">
                <th style="text-align:left;padding:2px 8px;">Indicator</th><th style="text-align:left;padding:2px 8px;">Correlation with yield</th>
                <th style="text-align:left;padding:2px 8px;">Observations</th><th style="text-align:left;padding:2px 8px;">Data notes</th></tr>
              {stat_rows}
            </table>""", unsafe_allow_html=True)
        st.caption("These results show how environmental conditions moved together with yield over time. They do not prove "
                   "that these factors caused yield changes.")
        st.caption("Limitations: only 9 annual observations exist, and environmental indicators move together season by "
                   "season, so one indicator's relationship cannot be isolated from the others.")

    # ---------------------------------------------------------------- 4. WHAT MANAGERS SHOULD KNOW
    kn = ex["know"]
    groups = [("#15803D", "Established — what the data shows", kn["established"]),
              ("#D97706", "Suggested by evidence — what may be related", kn["suggested"]),
              ("#6B7280", "Still unknown — what we need to find out", kn["unknown"])]
    g1, g2, g3 = st.columns(3)
    for col, (colour, title, items) in zip((g1, g2, g3), groups):
        lis = "".join(f"<li style='margin:2px 0;line-height:1.4;'>{i}</li>" for i in items)
        col.markdown(f"<div style='background:#FFFFFF;border:1px solid #C8D4BC;border-top:4px solid {colour};"
                     f"border-radius:10px;padding:8px 11px;height:100%;'>"
                     f"<div style='font-size:11.5px;font-weight:700;letter-spacing:0.04em;color:{colour};"
                     f"text-transform:uppercase;margin-bottom:3px;'>{e(title)}</div>"
                     f"<ul style='margin:0;padding-left:0.95rem;font-size:12.5px;color:#2B3A31;'>{lis}</ul></div>",
                     unsafe_allow_html=True)

    # breathing room between the three cards and the supplementary section
    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # ---------------------------------------------------------------- 5. LATEST-YEAR HIGHLIGHT — supplementary
    lt = ex["latest"]
    with st.expander(f"Supplementary: {lt['year']} vs {lt['prev']} (the latest year only — the analysis above covers {meta['years']})", expanded=False):
        c1, c2 = st.columns([1, 3])
        c1.metric(f"National change {lt['year']}", f"{lt['chg']:+,.0f} kg/ha", delta_color="off")
        rows = ""
        for c in lt["contribs"][:3]:
            colour = "#15803D" if c["own"] > 0 else "#B91C1C"
            flag = (f"<span style='background:#FFFBEB;border:1px solid #F3D28B;color:#4A2B05;border-radius:6px;"
                    f"padding:1px 7px;font-size:11px;font-weight:700;margin-left:6px;'>&#9888; Requires verification</span>"
                    if c["requires_verification"] else "")
            rows += (f"<div style='display:flex;align-items:center;gap:10px;margin:3px 0;font-size:12.5px;'>"
                     f"<span style='width:170px;font-weight:600;'>{e(c['granary'])}</span>"
                     f"<span style='font-weight:700;color:{colour};'>{c['own']:+,.0f} kg/ha</span>"
                     f"<span style='color:#6B7280;'>({c['pct']:+.1f}%)</span>{flag}</div>")
        c2.markdown(f"<div style='background:#F9FAF7;border:1px solid #E2E8DC;border-radius:10px;padding:8px 12px;'>{rows}</div>",
                    unsafe_allow_html=True)
        lv = ex["indicators"]
        lv_txt = " · ".join(f"{c['name']}: {c['value']}" for c in lv if c.get("value"))
        st.caption(f"Latest readings: {lv_txt}. A change of 20% or more is labelled 'Requires verification' — the "
                   "evidence only establishes that verification is needed, not why the change occurred.")
    st.caption(f"Next: the All-Granary Overview shows granary-level detail; Page 1 gives one granary's own evidence.")



def _render_yield_charts(df: pd.DataFrame):
    """Tier 3 (Meso Comparison): Interactive Granary Spotlight + Multi-year lines + Year-selectable Ranking."""
    d = df[["District", "Year", "Yield_kg_ha"]].dropna()
    if d.empty:
        return

    granaries = sorted(d.District.unique())
    cur_sel = st.session_state.get("granary")
    if cur_sel not in granaries:
        cur_sel = granaries[0]

    years = sorted(int(y) for y in d.Year.unique())
    latest = years[-1]

    st.markdown("### Compare Granary Performance Across Seasons")
    picked = st.selectbox(
        "Click to spotlight a granary across all charts below (synced with sidebar)",
        granaries,
        index=granaries.index(cur_sel),
        key="ov_inline_granary_picker",
    )
    if picked != cur_sel:
        st.session_state["_pending_granary"] = picked
        st.rerun()
    sel = picked

    col_line, col_rank = st.columns([1.15, 1.0], gap="large")

    with col_line:
        st.markdown("#### Multi-Year Yield Trajectory (kg/ha)")
        st.caption(f"**{sel}** is highlighted in bold green; click legend items to filter schemes.")
        fig = go.Figure()
        for g in granaries:
            s = d[d.District == g].sort_values("Year")
            on = g == sel
            fig.add_scatter(
                x=s.Year,
                y=s.Yield_kg_ha,
                mode="lines+markers",
                name=g,
                opacity=1.0 if on else 0.42,
                line=dict(width=4 if on else 1.5, color="#5C8210" if on else None),
                marker=dict(size=9 if on else 5),
                hovertemplate="%{x}: %{y:,.0f} kg/ha<extra>" + g + "</extra>",
            )
        fig.update_layout(
            height=410,
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis_title="Yield (kg/ha)",
            xaxis=dict(dtick=1),
            legend=dict(orientation="h", y=-0.28),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig, width="stretch", key="ov_yield_lines")

    with col_rank:
        st.markdown("#### Granary Ranking by Yield")
        rank_options = [f"Latest year ({latest})", "Average of all years"] + [str(y) for y in reversed(years[:-1])]
        basis = st.selectbox(
            "Rank granaries by",
            rank_options,
            index=0,
            key="ov_rank_basis",
        )

        if basis.startswith("Average"):
            r = d.groupby("District").Yield_kg_ha.mean().dropna().sort_values(ascending=False)
        else:
            chosen_yr = int(basis.split("(")[-1].rstrip(")")) if "(" in basis else int(basis)
            r = d[d.Year == chosen_yr].set_index("District").Yield_kg_ha.dropna().sort_values(ascending=False)

        if not r.empty:
            n = len(r)
            best, worst = r.index[0], r.index[-1]
            colour = [
                "#2e7d32" if g == best else "#c62828" if g == worst else "#1f6fb2" if g == sel else "#9aa5a0"
                for g in r.index
            ]
            bar = go.Figure(
                go.Bar(
                    x=r.values,
                    y=[f"#{i + 1}  {g}" for i, g in enumerate(r.index)],
                    orientation="h",
                    marker_color=colour,
                    marker_line_color=["#0B2117" if g == sel else "rgba(0,0,0,0)" for g in r.index],
                    marker_line_width=[2.5 if g == sel else 0 for g in r.index],
                    text=[f"{v:,.0f}" for v in r.values],
                    textposition="outside",
                    hovertemplate="%{y}: %{x:,.0f} kg/ha<extra></extra>",
                )
            )
            bar.update_layout(
                height=345,
                margin=dict(l=10, r=48, t=5, b=10),
                xaxis_title="Yield (kg/ha)",
                yaxis=dict(autorange="reversed"),
                showlegend=False,
                plot_bgcolor="#FFFFFF",
            )
            bar.update_xaxes(range=[0, float(r.max()) * 1.15])
            st.plotly_chart(bar, width="stretch", key="ov_yield_rank")

    if not r.empty and sel in r.index:
        i, v = list(r.index).index(sel), float(r[sel])
        up = r.index[i - 1] if i > 0 else None
        dn = r.index[i + 1] if i < n - 1 else None
        msg = [f"**{sel}** ranks **#{i + 1} of {n}** at **{v:,.0f} kg/ha** ({basis})."]
        msg.append(f"Next above: **{up}** ({r[up] - v:+,.0f} kg/ha)." if up else "Currently #1 nationally.")
        msg.append(f"Next below: **{dn}** ({r[dn] - v:+,.0f} kg/ha)." if dn else "Currently lowest nationally.")
        st.info(" ".join(msg))


def render(D):
    """Detailed PACE methodology & data documentation (inside bottom expander)."""
    n_g = len(D.ALL)
    y0, y1 = int(D.yh.Year.min()), int(D.yh.Year.max())
    st.markdown(f"#### About {APP_NAME} — {TAGLINE}")
    st.markdown(
        f"{APP_NAME} (CTS, the Cross-Granary Transfer System) brings reported yield, satellite vegetation data, weather and soil information of {n_g} Malaysian granaries "
        "together in one leak-free cross-granary transfer learning and governance dashboard."
    )
    c = st.columns(4)
    _card(c[0], "🕘", "What happened?", f"Explore reported yield year by year ({y0} to {y1}).", "Historical Yield & Model Accuracy")
    _card(c[1], "🔮", "What happens next?", "See 1–4 year outlooks and climate scenarios.", "Yield Forecast & Simulator")
    _card(c[2], "🛰️", "What is happening?", "Inspect crop condition, heading-stage nowcasts & resilience.", "Granary Field Map")
    _card(c[3], "💡", "What should we do?", "Review prescriptive advisories & log field decisions.", "Prescriptive Action Plan")

    st.markdown("##### Research problem and scope")
    st.write(RESEARCH_PROBLEM)
    st.dataframe(pd.DataFrame(SCOPE_ROWS, columns=["Item", "Scope"]), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame(PACE_ROWS, columns=["Stage", "Dashboard tab(s)", "What happens"]), hide_index=True, width="stretch")
    for line in RESEARCH:
        st.markdown(line)
    with st.expander("Model track record and known limits"):
        tab_reliability.render(D)
    st.caption(f"{CLOSING} · Decisions saved to: {store.describe(D.DATA_DIR)}.")


def render_overview_hub(D):
    """Cross-Farm Transfer System (CTS) shared landing page: introduction, role guidance and national yield analysis."""
    from acts_transfer import governance as gov
    from acts_transfer.freshness_loop import check_data_freshness, load_update_log
    from .tab_map import _map_table

    st.markdown("## Cross-Farm Transfer System (CTS)")
    st.caption("Big-picture yield performance, weather drivers, and AI forecast readiness across Peninsular Malaysia's granary schemes.")
    st.markdown(
        "CTS uses **transfer learning** to support paddy yield prediction across different granary schemes by leveraging knowledge "
        "from data-abundant granaries. Its purpose is to help KPKM Programme Managers understand yield performance, investigate "
        "contributing factors, and support evidence-based decisions."
    )

    with st.container(border=True):
        st.markdown("**New to CTS? Choose where to start.**")
        a, b = st.columns(2)
        a.markdown("**KPKM Programme Manager** · See which granaries need attention, investigate one and consider appropriate actions.")
        if a.button("Start with the All-Granary Overview →", key="hub_start_pm", type="primary", width="stretch"):
            st.session_state["nav_mode"] = "KPKM Programme Manager"
            st.session_state["kpkm_page_idx"] = -1
            st.session_state["scroll_top"] = True
            st.rerun()
        b.markdown("**Model Validator & Data Steward** · Check data quality, test forecast accuracy and sign off models.")
        if b.button("Open the Validator workspace →", key="hub_start_val", width="stretch"):
            st.session_state["nav_mode"] = "Model Validator & Data Steward"
            st.session_state["validator_step"] = 1
            st.session_state["scroll_top"] = True
            st.rerun()

    ds, dy = D.DATA_DIR / "transfer_stage_dataset.csv", D.DATA_DIR / "transfer_yield_dataset.csv"
    if not (ds.exists() or dy.exists()):
        st.warning("The granary-year table is missing, so the overview has no yield figures.")
        return

    df = _map_table(str(ds), str(dy), (ds if ds.exists() else dy).stat().st_mtime)
    years = sorted(int(y) for y in df.Year.unique())
    latest_year = years[-1]
    prev_year = years[-2] if len(years) >= 2 else latest_year
    latest = df[df.Year == latest_year]
    prev = df[df.Year == prev_year]

    reg = gov.load()
    n_app, n_loc, n_pend = gov.counts(D.ALL, reg)
    total = len(D.ALL)
    automl_summary = _load_automl_summary()
    n_pass = sum(
        1 for g in D.ALL if str(automl_summary.get(g, {}).get("gate_status", "")).upper() == "PASS"
    ) or n_app

    # ------------------------------------------------------------------ TIER 1: MACRO (5 Balanced #E7ECE0 KPIs)
    yoy_mean_delta = float(latest.Yield_kg_ha.mean() - prev.Yield_kg_ha.mean()) if not prev.empty else 0.0
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Harvest Year",
        f"{latest_year}",
        f"{years[0]}–{latest_year} panel",
        help="Latest official annual harvest season loaded in the dashboard.",
    )
    k2.metric(
        "National Avg Yield",
        f"{latest.Yield_kg_ha.mean():,.0f} kg/ha",
        f"{yoy_mean_delta:+,.0f} vs {prev_year}" if prev_year != latest_year else "Baseline year",
        help="Simple average yield across all monitored granaries.",
    )
    k3.metric(
        "Granary Schemes",
        f"{total} Active",
        "Peninsular Malaysia",
        help="Major irrigated paddy granaries tracked nationwide.",
    )
    k4.metric(
        "Satellite Clarity",
        f"{latest.Optical_Valid_Fraction.mean() * 100:.1f}%",
        "Cloud-free optical",
        help="Average share of 10-day Sentinel-2 optical windows free of heavy cloud cover.",
    )
    k5.metric(
        "Verified AI Models",
        f"{n_pass} / {total}",
        f"{n_app} signed off",
        help="Granaries passing the Negative-Transfer Safeguard Gate (ΔNT < 0).",
    )

    # Key Takeaway Callout Banner
    best_row = latest.loc[latest["Yield_kg_ha"].idxmax()]
    worst_row = latest.loc[latest["Yield_kg_ha"].idxmin()]
    direction = "rose" if yoy_mean_delta >= 0 else "dipped"
    st.markdown(
        f"""
        <div style="background:#FFFFFF; border-left:5px solid #769D18; border-radius:12px;
                    padding:16px 20px; margin:14px 0 18px 0; box-shadow:0 2px 8px rgba(11,33,23,0.05);">
            <div style="font-size:11.5px; font-weight:700; letter-spacing:0.06em; color:#769D18; text-transform:uppercase;">
                Key Takeaway · {latest_year} Season Snapshot
            </div>
            <div style="font-size:15px; color:#0B2117; margin-top:4px; line-height:1.5;">
                National yield averaged <b>{latest.Yield_kg_ha.mean():,.0f} kg/ha</b> ({direction} <b>{abs(yoy_mean_delta):,.0f} kg/ha</b> vs. {prev_year}).
                <b>{html.escape(str(best_row.District))}</b> led the country at <b>{best_row.Yield_kg_ha:,.0f} kg/ha</b>, while
                <b>{html.escape(str(worst_row.District))}</b> trailed at <b>{worst_row.Yield_kg_ha:,.0f} kg/ha</b>
                — a <b>{best_row.Yield_kg_ha - worst_row.Yield_kg_ha:,.0f} kg/ha</b> yield gap across schemes.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Compact 1-line data freshness status strip
    y_df = getattr(D, "yh", pd.DataFrame())
    fresh = check_data_freshness(y_df)
    log = load_update_log()
    pending_reqs = sum(1 for r in log.get("requests", []) if r.get("status") == "PENDING_STEWARD")
    if fresh.get("is_stale"):
        missing_str = ", ".join(map(str, fresh["missing_years"]))
        st.info(
            f"**Data Freshness Notice:** Official harvest records run through **{fresh['max_data_year']}** "
            f"(missing **{missing_str}** vs. system year {fresh['current_year']}) · "
            f"**Pending Data Requests:** {pending_reqs}."
        )

    # ------------------------------------------------------------------ TIER 2: MESO DRIVERS
    _render_national_anomaly_chart(df)

    # ------------------------------------------------------------------ TIER 3: MESO COMPARISON
    _render_yield_charts(df)

    st.markdown("### Granary Scorecard: Yield, Weather Drivers & AI Safety Status")
    st.caption(
        f"Side-by-side comparison of {prev_year} vs. {latest_year} yields, satellite visibility, and each granary's verified forecast model."
    )
    prev_map = prev.set_index("District")["Yield_kg_ha"].to_dict() if not prev.empty else {}
    rows = []
    for _, r in latest.sort_values("District").iterrows():
        g = r["District"]
        y_curr = float(r["Yield_kg_ha"])
        y_prev = prev_map.get(g)
        yoy = (y_curr - float(y_prev)) if y_prev is not None and pd.notna(y_prev) else np.nan
        info = automl_summary.get(g, {})
        gate = info.get("gate_status", "PASS" if gov.effective(g, reg)["status"] == "Approved" else "FALLBACK")
        d_nt = info.get("delta_nt")
        gate_str = f"{gate} ({d_nt:+.1f} kg/ha)" if isinstance(d_nt, (int, float)) else str(gate)
        rows.append(
            {
                "Granary": g,
                f"{prev_year} Yield": round(float(y_prev), 0) if y_prev is not None and pd.notna(y_prev) else None,
                f"{latest_year} Yield": round(y_curr, 0),
                "YoY Change": round(yoy, 0) if pd.notna(yoy) else None,
                "Satellite Clarity (%)": round(float(r["Optical_Valid_Fraction"]) * 100, 1),
                "Key Signal Regime": info.get("best_feature_set", "Meteo Anomalies (Z-Score)"),
                "AI Safety Gate": gate_str,
                "Sign-Off Status": gov.effective(g, reg)["status"],
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
        column_config={
            f"{prev_year} Yield": st.column_config.NumberColumn(format="%d kg/ha"),
            f"{latest_year} Yield": st.column_config.NumberColumn(format="%d kg/ha"),
            "YoY Change": st.column_config.NumberColumn(format="%+d kg/ha"),
            "Satellite Clarity (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
        },
    )

    # ------------------------------------------------------------------ TIER 4: about (the duplicate role-workspace launch
    # cards were removed following supervisor feedback: the same guidance, once, is at the top of this page)
    with st.expander("About the project, research methodology, and data sources (PACE)"):
        render(D)