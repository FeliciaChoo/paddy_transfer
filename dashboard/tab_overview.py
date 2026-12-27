"""Component 1 · Overview: the CTS landing page and national paddy yield & crop health analysis.

Layout progression (Monitor → Identify → See Evidence → Review and Decide):
  1. Compact header: plain-language CTS purpose, four-step workflow, role cards, data-freshness line.
  2. Executive KPI strip: national average yield, Needs Review, Check Data First, satellite clarity, safety-gate results.
  3. Priority Alert Strip + Granary Scorecard: the main decision-support component (status, YoY, own-baseline
     comparison, action tags, investigation) with a selected-row detail expander for full intervention text.
  4. Detailed Analysis (collapsed): the three national charts in sequence — annual yield, difference with previous
     year, Understanding Yield Variability — plus the full evidence breakdown and statistics.
  5. Evidence synthesis: established / suggested by evidence / still unknown.
  6. Compare Granary Performance Across Seasons: spotlight, trajectories, ranking.
  7. About CTS, Methodology & Governance (collapsed): scope, credits, methodology, governance, limits.
"""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import explain, store
from .about_config import APP_NAME, CLOSING, PACE_ROWS, RESEARCH, RESEARCH_PROBLEM, SCOPE_ROWS, TAGLINE


def _card(col, icon, title, body, where):
    with col.container(border=True):
        st.markdown(f"#### {icon} {title}")
        st.write(body)
        st.caption(where)


def _load_automl_summary() -> dict:
    """Load results/automl_granary_summary.json (per-granary view) if available so the Overview shows live gate
    verdicts. The file is written by pipeline/precompute_automl.py as {dataset_mtime, summary:[...]}; the
    per-granary dict is derived from the summary rows. Empty on any problem — values are never guessed."""
    return _automl_summary()


def _load_automl_raw() -> dict:
    """The raw JSON contents of results/automl_granary_summary.json ({} when missing or unreadable), for callers
    that read the file's own top-level fields such as its `summary` list."""
    p = Path("results/automl_granary_summary.json")
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


# Year-by-year national indicators, loaded once: the panel CSV is the source for rainfall, temperature, EVI and NDVI;
# vegetation indices are masked to their physical [0, 1] range so corrupted pixels never reach a chart (missing, not zero).
@st.cache_data(show_spinner=False)
def _panel_indicators():
    p = Path("malaysia_granary_annual_by_granary.csv")
    if not p.exists():
        p = Path("data/transfer_yield_dataset.csv")          # fallback: same granary-years, season-level indicators
    if not p.exists():
        return None
    src = pd.read_csv(p)
    ycol = "Yield_kg_ha" if "Yield_kg_ha" in src.columns else "Target_Yield"
    out = pd.DataFrame({"District": src.District, "Year": src.Year, "Yield_kg_ha": src[ycol]})
    for col, out_col in [("Annual_Rain_mm", "Rain_mm"), ("Mean_Temp_C", "Mean_Temp_C"), ("Mean_Temp_C_mean", "Mean_Temp_C"),
                         ("EVI_mean", "EVI_mean"), ("NDVI_mean", "NDVI_mean"),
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
    "Rain_mm": dict(label="Annual Rainfall", unit=" mm", fmt="{:,.0f}", kind="cont", low="drier", high="wetter",
                    meaning="Total rainfall over the calendar year for the granary (ERA5 reanalysis, summed from daily values); a few granary-years are missing."),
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


def _render_annual_yield_chart(df: pd.DataFrame):
    """Chart 1: the simple annual yield trend, first on the page.
    Scope label is scientifically accurate: the series is the unweighted mean of the granaries reporting in each
    year (all 9 in every year 2017-2025), NOT an official national statistic — DOSM's granary-area series differs
    because it combines ten granary areas. Unit: kg/ha, verified against DOSM Table 9.2 (also kg/ha)."""
    panel = _panel_indicators()
    src = panel if panel is not None else (df.copy() if "Year" in df.columns else None)
    if src is None or "Yield_kg_ha" not in src.columns:
        return None
    ym = src.groupby("Year")["Yield_kg_ha"].agg(["mean", "count"])
    ym = ym[ym["count"] > 0]
    if ym.empty:
        return None
    fig = go.Figure()
    fig.add_scatter(x=ym.index, y=ym["mean"], mode="lines+markers",
                    line=dict(color="#15803D", width=3), marker=dict(size=8),
                    name="Average yield",
                    hovertemplate="%{x}: %{y:,.0f} kg/ha<extra></extra>")
    last_year = int(ym.index[-1])
    fig.add_scatter(x=[last_year], y=[float(ym["mean"].iloc[-1])], mode="markers",
                    marker=dict(size=13, color="rgba(0,0,0,0)", line=dict(color="#0B2117", width=3)),
                    name=f"Latest year ({last_year})", showlegend=True,
                    hovertemplate=f"{last_year}: %{{y:,.0f}} kg/ha<extra></extra>")
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(dtick=1, title="Year"),
        yaxis_title="Yield (kg/ha)",
        legend=dict(orientation="h", y=-0.3),
        plot_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig, width="stretch", key="ov_annual_yield_chart")
    n = int(ym["count"].max())
    same = int(ym["count"].nunique()) == 1
    cov = f"{n} granaries in every year" if same else "coverage: " + ", ".join(f"{int(y)}: {int(c)}" for y, c in zip(ym.index, ym['count']))
    st.caption(f"Average yield across the {n} reporting granaries ({int(ym.index[0])}–{last_year}), in kg/ha — an average "
               f"of granary-level reported yields, not an official national statistic. Coverage: {cov}.")
    st.caption("Unit: kg/ha (1 t/ha = 1,000 kg/ha), the unit used in Department of Statistics Malaysia (DOSM) paddy "
               "tables, e.g. Table 9.2. The values plotted come from the project's granary records, not from that table.")
    return ym


def _render_annual_interpretation(series_list, src):
    """Year-selectable, non-causal summary built only from the values on the anomaly chart."""
    z = {label: v for label, v, _c, _w in series_list}
    years = sorted((int(y) for y in z["Reported Yield (kg/ha)"].index), reverse=True)
    year = st.selectbox("Year", years, index=0, key="ov_narrative_year")
    values = {k: float(v.loc[year]) for k, v in z.items() if year in v.index}
    with st.container(border=True):
        title, body = explain.annual_summary(year, values)
        st.markdown(f"**{title}**")
        st.write(body)


def _render_national_anomaly_chart(df: pd.DataFrame):
    """Chart 3: standardised (z-score) anomalies of the yearly granary-averaged indicators. Retitled to a
    non-causal name: the chart shows observed environmental patterns, not proven causes."""
    st.markdown("#### Understanding Yield Variability: Weather and Crop Greenness Anomalies")
    st.caption("How far above or below usual each measure was (in standard deviations, SD). Zero is the 2017–2025 average.")

    panel = _panel_indicators()
    if panel is not None:
        src = panel
    else:
        src = df.copy() if "Year" in df.columns else None
    if src is None or "Year" not in src.columns:
        return

    candidate_cols = [
        ("Yield_kg_ha", "Reported Yield (kg/ha)", "#0B2117", 3.5),
        ("Rain_mm", "Annual Rainfall", "#1f6fb2", 2.0),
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
    fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8", line_width=1.2, annotation_text="Usual level")
    for label, z, color, width in series_list:
        fig.add_scatter(
            x=z.index,
            y=z.values,
            mode="lines+markers",
            name=label,
            line=dict(color=color, width=width),
            marker=dict(size=8 if width > 2.5 else 5),
            hovertemplate="%{x}: %{y:+.2f}<extra>" + label + "</extra>",
        )
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=15, b=10),
        yaxis_title="How far above or below usual",
        xaxis=dict(dtick=1),
        legend=dict(orientation="h", y=-0.25),
        plot_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig, width="stretch", key="ov_national_sd_chart")

    _render_annual_interpretation(series_list, src)


def _render_change_shares(df: pd.DataFrame):
    """Each granary's arithmetic share of the change in the national average, first year to last year."""
    w = df.pivot(index="District", columns="Year", values="Yield_kg_ha")
    first, last = int(w.columns.min()), int(w.columns.max())
    w = w[[first, last]].dropna()
    if w.empty or first == last:
        return
    own = w[last] - w[first]
    share = (own / len(w)).sort_values(ascending=False)
    total = float(share.sum())
    rows = ""
    for g, c in share.items():
        colour, icon = ("#15803D", "&#9650;") if c >= 0 else ("#B91C1C", "&#9660;")
        width = abs(c) / max(share.abs().max(), 1) * 100
        num = "flex:none;white-space:nowrap;text-align:right;"
        rows += (f"<div style='display:flex;align-items:center;gap:10px;margin:3px 0;font-size:13px;color:#2B3A31;min-width:620px;'>"
                 f"<span style='flex:none;width:185px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'>{icon} {html.escape(g)}</span>"
                 f"<div style='flex:1;background:#E5E7EB;height:9px;border-radius:5px;'>"
                 f"<div style='background:{colour};height:9px;border-radius:5px;width:{width:.0f}%;'></div></div>"
                 f"<span style='{num}width:125px;font-weight:700;color:{colour};'>{c:+,.1f} to national</span>"
                 f"<span style='{num}width:120px;'>{own[g]:+,.0f} kg/ha own</span>"
                 f"<span style='{num}width:60px;color:#6B7280;'>{own[g] / w.loc[g, first] * 100:+.1f}%</span></div>")
    with st.expander(f"Where did the {first}–{last} change come from?", expanded=False):
        st.caption(f"Each granary's share of the national {total:+,.0f} kg/ha change.")
        st.markdown(f"<div style='background:#FFFFFF;border:1px solid #C8D4BC;border-radius:10px;padding:8px 12px;overflow-x:auto;'>{rows}</div>",
                    unsafe_allow_html=True)
        st.caption("Left: share of the national change · middle: the granary's own yield change · right: its own % change. "
                   "Shares add up to the national change. This is arithmetic, not a causal explanation.")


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
                    cliponaxis=False,
                    hovertemplate="%{y}: %{x:,.0f} kg/ha<extra></extra>",
                )
            )
            # the axis extends well past the largest bar so outside-placed labels are never clipped at the edge
            bar.update_layout(
                height=345,
                margin=dict(l=10, r=64, t=5, b=10),
                xaxis_title="Yield (kg/ha)",
                yaxis=dict(autorange="reversed"),
                showlegend=False,
                plot_bgcolor="#FFFFFF",
            )
            bar.update_xaxes(range=[0, float(r.max()) * 1.28])
            st.plotly_chart(bar, width="stretch", key="ov_yield_rank")

    if not r.empty and sel in r.index:
        i, v = list(r.index).index(sel), float(r[sel])
        up = r.index[i - 1] if i > 0 else None
        dn = r.index[i + 1] if i < n - 1 else None
        def gap(other):
            return f"**{other}** ({r[other] - v:+,.0f} kg/ha)".replace("(-", "(−")

        when = "average of all years" if basis.startswith("Average") else f"in {latest if basis.startswith('Latest') else basis}"
        with st.container(border=True):
            st.markdown(f"**Selected:** **{sel}** — **#{i + 1} of {n}** (**{v:,.0f} kg/ha**, {when})  \n"
                        f"**Next above:** {gap(up) if up else 'none, ranked first'}  \n"
                        f"**Next below:** {gap(dn) if dn else 'none, ranked last'}")


def render(D):
    """About CTS, Methodology & Governance: PACE methodology and data documentation (inside a collapsed expander
    on the Overview hub, so the main page stays operational). Personal project metadata rows that have no value
    on file are hidden rather than shown as placeholders."""
    n_g = len(D.ALL)
    y0, y1 = int(D.yh.Year.min()), int(D.yh.Year.max())
    st.markdown(f"#### About {APP_NAME} — {TAGLINE}")
    st.markdown(
        f"{APP_NAME} brings reported yield, satellite vegetation data, weather and soil information of {n_g} Malaysian granaries "
        "together to support granary-level monitoring and review: it monitors paddy performance, screens which granaries "
        "need attention, and supports the review of recommended management actions."
    )
    c = st.columns(4)
    _card(c[0], None, "What happened?", f"Explore reported yield year by year ({y0} to {y1}).", "Historical Yield & Model Accuracy")
    _card(c[1], None, "What happens next?", "See 1–4 year outlooks and climate scenarios.", "Yield Forecast & Simulator")
    _card(c[2], None, "What is happening?", "Inspect crop condition, heading-stage nowcasts & resilience.", "Granary Field Map")
    _card(c[3], None, "What should we do?", "Review prescriptive advisories & log field decisions.", "Prescriptive Action Plan")

    st.markdown("##### Research and development")
    for line in RESEARCH:
        text = str(line).strip()
        if not text:
            continue
        label, _, value = text.partition(":")
        if not value.strip():
            continue                                          # no value on file: the row is hidden, not shown as a placeholder
        st.markdown(f"{html.escape(label)}: {html.escape(value)}")
    st.caption("Personal project details (developer, supervisor, contact) are not on file in the project documentation; "
               "they can be filled in through dashboard/about_config.py without touching any other file.")

    st.markdown("##### Research problem and scope")
    st.write(RESEARCH_PROBLEM)
    st.dataframe(pd.DataFrame(SCOPE_ROWS, columns=["Item", "Scope"]), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame(PACE_ROWS, columns=["Stage", "Dashboard tab(s)", "What happens"]), hide_index=True, width="stretch")
    st.caption(CLOSING)


def _gate_table():
    """One row per granary from results/automl_granary_summary.json (the precompute cache summary),
    indexed by granary name: gate verdict, Delta_NT, feature regime. Empty on any problem — never guessed."""
    p = Path("results/automl_granary_summary.json")
    if not p.exists():
        return pd.DataFrame(columns=["Granary"])
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return pd.DataFrame(columns=["Granary"])
    rows = raw.get("summary", []) if isinstance(raw, dict) else []
    if not isinstance(rows, list):
        return pd.DataFrame(columns=["Granary"])
    df = pd.DataFrame(rows)
    if df.empty or "Granary" not in df.columns:
        return pd.DataFrame(columns=["Granary"])
    return df.set_index("Granary")


def _automl_summary():
    """Kept for callers that read the old per-granary dict (gate_status/delta_nt/best_feature_set keys)."""
    t = _gate_table()
    if t.empty:
        return {}
    out = {}
    for g, r in t.iterrows():
        out[g] = {"gate_status": r.get("Verdict"), "delta_nt": r.get("Delta_NT (kg/ha)"),
                  "best_feature_set": r.get("Feature Regime")}
    return out


def _freshness_text(D):
    """One-line data freshness note: records through <year> · Missing <years> · Pending requests: <n>.
    Dynamically sourced from the yield history and the update log; nothing is claimed that is not on file."""
    from acts_transfer.freshness_loop import check_data_freshness, load_update_log

    y_df = getattr(D, "yh", pd.DataFrame())
    fresh = check_data_freshness(y_df)
    if fresh.get("max_data_year") is None:
        return "Data freshness: no harvest records on file."
    parts = [f"Records through {fresh['max_data_year']}"]
    if fresh.get("is_stale"):
        missing = ", ".join(map(str, fresh.get("missing_years", [])))
        parts.append(f"missing {missing}" if missing else "no newer year on file")
    try:
        log = load_update_log()
        pending = sum(1 for r in log.get("requests", []) if r.get("status") == "PENDING_STEWARD")
    except Exception:
        pending = 0
    parts.append(f"pending requests: {pending}")
    return "Data freshness: " + " · ".join(parts)


def _own_baseline(g_hist):
    """Mean of the granary's valid 2017–2024 yields (its own historical baseline), or NaN when none exists.
    `g_hist` is that granary's complete yield history, incl. any reference year."""
    h = g_hist[(g_hist.Year <= 2024) & g_hist.Yield_kg_ha.notna()]
    return float(h.Yield_kg_ha.mean()) if len(h) else np.nan


def _render_scorecard_and_alerts(D, df, latest, prev, latest_year, prev_year, gates, reg):
    """Section 3: the Priority Alert Strip (one compact line per triggering rule family, from portfolio.assess)
    and the Granary Scorecard immediately below the KPI strip — the main decision-support component."""
    from . import portfolio as _P

    t_screen = _P.assess(D, int(latest_year))
    levels = t_screen.set_index("Granary")["Level"].to_dict()
    review_names = t_screen[t_screen.Level == "review"].Granary.tolist()
    jump_names = t_screen[t_screen.Jump == True].Granary.tolist()  # noqa: E712  (pandas bool column)
    shared_names = [r.Granary for r in t_screen.itertuples() if str(getattr(r, "Shares_series_with", "")) or False]
    low_opt = t_screen[t_screen.Optical.notna() & (t_screen.Optical < _P.OPTICAL_MIN)].Granary.tolist()

    _render_alerts(t_screen, latest_year, prev_year, review_names, jump_names, shared_names, low_opt)

    st.markdown("#### Granary Scorecard")
    st.caption(f"Quick triage list for {latest_year}: see which granaries need attention, which need a data check first, "
               f"and how each compares against {prev_year} and its own 2017–2024 usual level.")
    prev_map = prev.set_index("District")["Yield_kg_ha"].to_dict()
    rows = []
    for _, r in latest.sort_values("District").iterrows():
        g = r["District"]
        y_curr = float(r["Yield_kg_ha"])
        y_prev = prev_map.get(g)
        yoy = (y_curr - float(y_prev)) if y_prev is not None and pd.notna(y_prev) else np.nan
        own = _own_baseline(df[df.District == g])
        own_pct = ((y_curr - own) / own * 100) if (np.isfinite(own) and own != 0 and pd.notna(y_curr)) else np.nan
        n_seasons = int(df[(df.District == g) & (df.Year <= 2024) & (df.Yield_kg_ha.notna())].shape[0])
        lvl = levels.get(g)
        gate = str(gates.loc[g, "Verdict"]) if g in gates.index else ("PASS" if gov_status_approved(D, reg, g) else "FALLBACK")
        rows.append(
            {
                "Status": {"review": "⚠️ ", "data": "ℹ️ ", "routine": "✓ "}.get(lvl, "") + _P.status_text(lvl) if lvl else "Further assessment required",
                "Granary": g,
                f"{latest_year} Yield": round(y_curr, 0),
                f"{prev_year} Yield": round(float(y_prev), 0) if y_prev is not None and pd.notna(y_prev) else None,
                f"Change from {prev_year} (kg/ha)": round(yoy, 0) if pd.notna(yoy) else None,
                "Past Avg (2017–2024)": round(own, 0) if np.isfinite(own) else None,
                "vs. Past Avg (%)": round(own_pct, 1) if pd.notna(own_pct) else None,
                "Data check": "Data-check flag (20%+ jump)" if g in jump_names else "—",
                "Clear Satellite View": round(float(r["Optical_Valid_Fraction"]) * 100, 1),
                "Forecast": "Forecast Ready" if gate.upper() == "PASS" else "Using own history only",
                "Sign-Off Status": gov_status(D, reg, g),
            }
        )
    show = pd.DataFrame(rows)
    show = show.sort_values(
        by=["Status", f"Change from {prev_year} (kg/ha)"],
        key=lambda s: s.map(lambda v: 0 if "Needs Review" in str(v) else (1 if "Check Data First" in str(v) else 2)) if s.name == "Status" else s,
        ascending=[True, True],
        na_position="last",
    ).reset_index(drop=True)
    names = list(show.Granary)
    picked_rows = lambda: (st.session_state.get("ov_scorecard") or {}).get("selection", {}).get("rows", [])
    rows_now = list(picked_rows())
    if rows_now != st.session_state.get("_ov_last_sel"):       # a new table click wins over an earlier pill click
        st.session_state["_ov_last_sel"] = rows_now
        if rows_now and rows_now[0] < len(names):
            st.session_state["ov_scorecard_pick"] = names[rows_now[0]]
    if st.session_state.get("ov_scorecard_pick") not in names:
        st.session_state["ov_scorecard_pick"] = names[0]
    pick = st.session_state["ov_scorecard_pick"]
    st.dataframe(
        show.style.apply(lambda r: ["background-color:#DCEFC2;font-weight:700" if r.Granary == pick else ""] * len(r), axis=1),
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="ov_scorecard",
        column_order=["Status", "Granary", f"{latest_year} Yield", f"{prev_year} Yield",
                      f"Change from {prev_year} (kg/ha)", "Past Avg (2017–2024)", "vs. Past Avg (%)"],
        column_config={
            "Status": st.column_config.TextColumn(width=150, help="Needs Review → Check Data First → Normal."),
            f"{latest_year} Yield": st.column_config.NumberColumn(format="%d kg/ha"),
            f"{prev_year} Yield": st.column_config.NumberColumn(format="%d kg/ha"),
            f"Change from {prev_year} (kg/ha)": st.column_config.NumberColumn(format="%+d"),
            "Past Avg (2017–2024)": st.column_config.NumberColumn(format="%d kg/ha", help="This granary's own average, not a national one."),
            "vs. Past Avg (%)": st.column_config.NumberColumn(format="%+.1f"),
            "Clear Satellite View": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
            "Forecast": st.column_config.TextColumn(help="'Using own history only': the forecast uses this granary's past yields, not other granaries'."),
        },
    )
    _render_scorecard_detail(D, t_screen, show)


def _pick_granary(g):
    st.session_state["ov_scorecard_pick"] = g


def _pills(names, group):
    cols = st.columns(3)
    for i, g in enumerate(names):
        cols[i % 3].button(g, key=f"pill_{group}_{g}", on_click=_pick_granary, args=(g,), width="stretch")


def _render_alerts(t, year, prev_year, review, jumps, shared, low_opt):
    """Two short cards; each granary is a button that selects it in the scorecard and detail panel."""
    def count(n):
        return f"{n} granar{'y' if n == 1 else 'ies'}"

    data = list(t[t.Level == "data"].Granary)
    data += [g for g in jumps if g not in data]
    st.markdown("#### Priority Alerts")
    if review:
        behind = any(x[1] == "crop_behind" for reasons in t.Reasons for x in reasons)
        st.warning(f"**Needs Review ({count(len(review))})**  \n"
                   f"Yield is **well below its usual level**{' or satellite greenness is **lagging**' if behind else ''}.",
                   icon="⚠️")
        _pills(review, "review")
    if data:
        lines = [f"**Check Data First ({count(len(data))})**"]
        if jumps:
            rose = all(t.set_index("Granary").Change_pct[g] > 0 for g in jumps)
            lines.append(f"Yield {'rose' if rose else 'changed'} **20% or more** from {prev_year} to {year}: {', '.join(jumps)}.")
            lines.append("**Confirm how yield was counted** before ranking or forecasting.")
        if shared:
            lines.append(f"**Same yield figures reported:** {', '.join(shared)}.")
        if low_opt:
            lines.append(f"**Few clear satellite images:** {', '.join(low_opt)}.")
        st.info("  \n".join(lines), icon="ℹ️")
        _pills(data, "data")
    if not review and not data:
        st.success("No granary needs review or a data check.")


def gov_status(D, reg, g):
    from acts_transfer import governance as gov

    return gov.effective(g, reg)["status"]


def gov_status_approved(D, reg, g):
    return gov_status(D, reg, g) == "Approved"


def _action_tag(level, yoy):
    """A short action label mapped from the existing screening classification — presentation only."""
    if level == "review":
        return "Priority Review"
    if level == "data":
        return "Check Data First"
    return "Routine"


def _render_diff_with_previous_year(df: pd.DataFrame):
    """Chart 2: the year-to-year difference of the national average yield (current year minus previous year)."""
    st.markdown("#### Difference vs Previous Year")
    ym = df.groupby("Year")["Yield_kg_ha"].mean().dropna()
    if len(ym) < 2:
        st.info("At least two years of records are needed to show year-to-year differences.")
        return
    yoy = ym.diff().dropna()
    fig = go.Figure()
    fig.add_bar(
        x=yoy.index,
        y=yoy.values,
        marker_color=["#15803D" if v > 0 else ("#B91C1C" if v < 0 else "#9CA3AF") for v in yoy.values],
        text=[f"{v:+,.0f}" for v in yoy.values],
        textposition="outside",
        hovertemplate="%{x}: %{y:+,.0f} kg/ha<extra></extra>",
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8", line_width=1)
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(dtick=1, title="Year"),
        yaxis_title="Difference vs previous year (kg/ha)",
        showlegend=False,
        plot_bgcolor="#FFFFFF",
    )
    fig.update_yaxes(range=[float(yoy.min()) * 1.25 - 60, float(yoy.max()) * 1.25 + 60])
    st.plotly_chart(fig, width="stretch", key="ov_yoy_diff_chart")
    st.caption(f"Year-to-year difference of the national average yield (each year minus the year before, kg/ha), {int(ym.index[0])}–{int(ym.index[-1])}. "
               "Bars above zero are increases, below zero decreases. Same series as the chart above — an average of granary-level reported yields, not an official national statistic.")


def _plain_reason(reason, r, row):
    """(finding, why it matters, next step) in short plain English for one screening reason."""
    code = reason[1]
    if code == "yield_low":
        pct = row["vs. Past Avg (%)"]
        gap = f" (**{pct:+.1f}%** vs. past average)" if pd.notna(pct) else ""
        return (f"Yield was {r.Yield:,.0f} kg/ha{gap}.",
                "It may be a poor season or a reporting issue.",
                "Check the yield history, then ask the granary office what happened.")
    if code == "jump":
        return (f"Yield {'rose' if r.Change_pct > 0 else 'fell'} **{abs(r.Change_pct):.1f}%** in one year.",
                "Large jumps often come from a change in how yield was counted.",
                "Confirm how yield was counted before comparing or forecasting.")
    return reason[2], reason[3], reason[4]


def _render_scorecard_detail(D, t_screen, show):
    """OV-005: full intervention detail for the scorecard row the user selects — the table itself only shows the
    short Action Tag, so nothing is truncated and nothing needs to be repeated in every row."""
    from . import portfolio as _P

    names = list(show.Granary)
    if not names:
        return
    sel = st.session_state.get("ov_scorecard_pick")
    if sel not in names:
        sel = names[0]
        st.session_state["ov_scorecard_pick"] = sel
    with st.container(border=True):
        r = t_screen[t_screen.Granary == sel].iloc[0]
        row = show[show.Granary == sel].iloc[0]
        st.markdown("#### Selected granary detail")
        st.markdown(f"**{sel}** · {r.State}")
        finding, why, step = [], [], []
        for x in r.Reasons:
            f, w, n = _plain_reason(x, r, row)
            finding.append(f)
            why.append(w)
            if x[0] == r.Level:
                step.append(n)
        if not r.Reasons:
            finding, why, step = ["No review rule triggered."], ["Nothing unusual in the current evidence."], ["Keep routine monitoring."]
        sd = f"{r.Yield_z:+.2f} standard deviations (SD) from its own average" if pd.notna(r.Yield_z) else None
        st.markdown(f"- **Status:** **{row['Status']}** · {row['Forecast']} · Sign-off: {row['Sign-Off Status']}\n"
                    f"- **Finding:** {' '.join(finding)}\n"
                    f"- **Why it matters:** {' '.join(why)}\n"
                    f"- **Next step:** {' '.join(step)}", help=sd)
        st.button(f"Investigate {sel} in the Programme Manager workspace →", key="ov_scorecard_go",
                  type="primary", on_click=_P.open_granary, args=(sel, 0))


def render_overview_hub(D):
    """Cross-Farm Transfer System (CTS) shared landing page, laid out for a Programme Manager:
    compact header -> Executive KPI strip -> Priority Alert Strip + Granary Scorecard -> Detailed Analysis
    (collapsed) -> evidence synthesis -> season comparison -> About CTS & Methodology (collapsed)."""
    from acts_transfer import governance as gov
    from acts_transfer.freshness_loop import check_data_freshness, load_update_log
    from .tab_map import _map_table

    # ------------------------------------------------ SECTION 1 — compact header, workflow, data freshness
    st.markdown("## Cross-Farm Transfer System (CTS)")
    st.caption("Big-picture yield performance, weather patterns, and forecast readiness across Peninsular Malaysia's granary schemes.")
    with st.expander("What is CTS?", expanded=False):
        st.write("CTS stands for Cross-Farm Transfer System. It helps KPKM officers monitor paddy yield across granaries "
                 "and see which ones need a closer look. Where one granary has a short record, it can learn from the "
                 "records of others, and it does so only when that passes a safety check.")
    st.markdown(
        "**How to use it:** <span style='color:#3F5B1B'>Monitor</span> the national picture → "
        "<span style='color:#3F5B1B'>Identify</span> granaries that need a closer look → "
        "see the <span style='color:#3F5B1B'>Evidence</span> → "
        "<span style='color:#3F5B1B'>Review</span> and decide the action with your officers.",
        unsafe_allow_html=True,
    )
    st.caption(_freshness_text(D))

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
    gates = _gate_table()
    n_pass = sum(1 for g in D.ALL if g in gates.index and str(gates.loc[g, "Verdict"]).upper() == "PASS") or n_app

    # ------------------------------------------------ SECTION 2 — Executive KPI strip (5 indicators)
    yoy_mean_delta = float(latest.Yield_kg_ha.mean() - prev.Yield_kg_ha.mean()) if not prev.empty else 0.0
    n_obs = int(len(df))
    from . import portfolio as _P
    t_screen = _P.assess(D, int(latest_year)).set_index("Granary")
    n_review = int((t_screen.Level == "review").sum()) if len(t_screen) else 0
    n_data = int((t_screen.Level == "data").sum()) if len(t_screen) else 0
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "National Avg Yield",
        f"{latest.Yield_kg_ha.mean():,.0f} kg/ha",
        f"{yoy_mean_delta:+,.0f} vs {prev_year}" if prev_year != latest_year else "Baseline year",
        help=f"Simple average across all {total} monitored granaries ({latest_year}) — an average of granary-level "
             f"reported yields, not an official national statistic.",
    )
    k2.metric(
        "Needs Review",
        n_review,
        f"of {total} granaries", delta_color="off",
        help="Granaries whose reported yield is well below their own average, or whose latest satellite check says the crop is behind.",
    )
    k3.metric(
        "Check Data First",
        n_data,
        "Confirm data first",
        help="Granaries where the evidence needs confirming before judging: a large yield jump, shared figures, few clear satellite images, or no reported yield.",
    )
    k4.metric("Clear Satellite View", f"{latest.Optical_Valid_Fraction.mean() * 100:.0f}%", f"{latest_year}", delta_color="off",
              help="How often the satellite could see the fields without heavy cloud.")
    k5.metric("Forecast Ready", f"{n_pass} of {total} granaries" if (len(gates) or n_app) else "Not checked yet", f"{n_app} signed off", delta_color="off",
              help="Granaries that passed the automated forecast checks. Passing is not the same as Validator sign-off.")

    st.markdown("#### National Paddy Yield by Year")
    _render_annual_yield_chart(df)
    _render_diff_with_previous_year(df)
    _render_national_anomaly_chart(df)

    _render_scorecard_and_alerts(D, df, latest, prev, latest_year, prev_year, gates, reg)
    _render_yield_charts(df)
    _render_change_shares(df)

    st.markdown("#### Open a workspace")
    with st.container(border=True):
        from . import login as _login
        _ws = _login.role_label(_login.current_role())
        # login disabled (test suite): the original two entry buttons, unchanged behaviour
        # authenticated: each card opens only the workspace the account's role is entitled to
        # public visitor: both cards ask for sign-in (never grant the workspace)
        if _login.disabled():
            r1, r2 = st.columns(2)
            r1.markdown("**KPKM Programme Manager** · See which granaries need attention, investigate one and consider actions.")
            if r1.button("Start with the All-Granary Overview →", key="hub_start_pm", type="primary", width="stretch"):
                st.session_state["nav_mode"] = "KPKM Programme Manager"
                st.session_state["kpkm_page_idx"] = -1
                st.session_state["scroll_top"] = True
                st.rerun()
            r2.markdown("**Model Validator & Data Steward** · Check data quality, test forecast accuracy and sign off models.")
            if r2.button("Open the Validator workspace →", key="hub_start_val", width="stretch"):
                st.session_state["nav_mode"] = "Model Validator & Data Steward"
                st.session_state["validator_step"] = 0                  # Start Here: the validation overview
                st.session_state["scroll_top"] = True
                st.rerun()
        elif _ws == "KPKM Programme Manager":
            r1, r2 = st.columns(2)
            r1.markdown("**KPKM Programme Manager** · See which granaries need attention, investigate one and consider actions.")
            if r1.button("Start with the All-Granary Overview →", key="hub_start_pm", type="primary", width="stretch"):
                st.session_state["nav_mode"] = "KPKM Programme Manager"
                st.session_state["kpkm_page_idx"] = -1
                st.session_state["scroll_top"] = True
                st.rerun()
            r2.markdown("**Model Validator & Data Steward** · This workspace is open to Data Steward accounts.")
            r2.info("You are signed in as a KPKM Programme Manager, so the Validator workspace stays closed to this account.")
        elif _ws == "Model Validator & Data Steward":
            r1, r2 = st.columns(2)
            r1.markdown("**KPKM Programme Manager** · This workspace is open to Programme Manager accounts.")
            r1.info("You are signed in as a Data Steward, so the Programme Manager workspace stays closed to this account.")
            r2.markdown("**Model Validator & Data Steward** · Check data quality, test forecast accuracy and sign off models.")
            if r2.button("Open the Validator workspace →", key="hub_start_val", width="stretch"):
                st.session_state["nav_mode"] = "Model Validator & Data Steward"
                st.session_state["validator_step"] = 0                  # Start Here: the validation overview
                st.session_state["scroll_top"] = True
                st.rerun()
        else:
            # public visitor: the cards explain the two workspaces and ask for credentials —
            # selecting a workspace never grants its permissions
            r1, r2 = st.columns(2)
            r1.markdown("**KPKM Programme Manager** · See which granaries need attention, investigate one and consider actions.")
            if r1.button("Sign in to open →", key="hub_start_pm", type="primary", width="stretch"):
                st.session_state["auth_action"] = "login"
                st.session_state["auth_workspace"] = "KPKM Programme Manager"
                st.session_state["scroll_top"] = True
                st.rerun()
            r2.markdown("**Model Validator & Data Steward** · Check data quality, test forecast accuracy and sign off models.")
            if r2.button("Sign in to open →", key="hub_start_val", width="stretch"):
                st.session_state["auth_action"] = "login"
                st.session_state["auth_workspace"] = "Model Validator & Data Steward"
                st.session_state["scroll_top"] = True
                st.rerun()
            st.caption("Each workspace opens only for the account role assigned to it. New to CTS? Ask an "
                       "administrator for an account, or create one from the Sign In page.")
