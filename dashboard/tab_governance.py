"""PACE V8 governance views: one workspace per role, linked by results/governance_registry.json.

  Model Validator & Data Steward  writes the registry (tab 5: dual-criteria check, then Approve or Reject).
  KPKM Programme Manager          reads it (tabs 1, 3, 4, 5): the Approved Transfer forecast with a green badge, or the validated local baseline with an amber one.
                                  This role never runs, configures or sees a model parameter.
"""
import numpy as np
import pandas as pd
import streamlit as st

from acts_transfer import governance as gov
from acts_transfer.scenarios import SCENARIOS, scenario_shifts

from . import tab_overview
from .ui import selected_granary

ROLE_KPKM, ROLE_VAL = "KPKM Programme Manager", "Model Validator & Data Steward"
BASELINE_LABEL = {"season_trend": "Season trend", "persistence": "Persistence (last year's yield)", "target_mean": "Target mean", "target_only": "Target-only Ridge"}


def role():
    return st.session_state.get("workspace_role", ROLE_KPKM)


def _badge(eff):
    {"success": st.success, "warning": st.warning}[eff["kind"]](f"**{eff['badge']}**")


# ------------------------------------------------------------------------------------------------ local baselines for granaries with no sign-off
def local_backtest(yh_g: pd.DataFrame, min_train=3):
    """expanding-window back-test of the two yield-history baselines for one granary: season trend and persistence (past years only)"""
    h = yh_g.sort_values("Year")
    yr, y = h.Year.values.astype(float), h.Yield.values
    rows = []
    for k in range(1, len(h)):
        row = dict(season=int(yr[k]), actual=float(y[k]), persistence=float(y[k - 1]), season_trend=np.nan)
        if k >= min_train:
            row["season_trend"] = float(np.polyval(np.polyfit(yr[:k], y[:k], 1), yr[k]))
        rows.append(row)
    return pd.DataFrame(rows)


def local_outlook(yh_g: pd.DataFrame, seasons, min_train=3):
    """season-trend outlook with a band measured h seasons ahead on this granary's own history and widened with the horizon (never flat)"""
    h = yh_g.sort_values("Year")
    yr, y = h.Year.values.astype(float), h.Yield.values
    last = yr.max()
    c = np.polyfit(yr, y, 1) if len(h) >= 3 else (0.0, float(y.mean()))
    errs = {}
    for hz in range(1, 5):
        e = []
        for end in range(min_train, len(h)):
            if end - 1 + hz < len(h):
                e.append(abs(np.polyval(np.polyfit(yr[:end], y[:end], 1), yr[end - 1 + hz]) - y[end - 1 + hz]))
        if len(e) >= 2:
            errs[hz] = float(np.percentile(e, 80))
    rows = []
    for s in seasons:
        hz = int(round(s - last))
        b1 = errs.get(1, float(np.std(y)))
        band = b1 * np.sqrt(max(hz, 1))                                       # never narrower than the one-season error widened by sqrt(horizon)
        if errs:
            hh = min(hz, max(errs))
            band = max(band, errs[hh] * (np.sqrt(hz / hh) if hh != hz else 1.0))
        p = float(np.polyval(c, s))
        rows.append(dict(season=int(s), predicted=p, low=p - band, high=p + band))
    return rows


def _served(eff, scenario):
    """(rows, label, is_transfer) for the model the KPKM view serves for this granary under a scenario"""
    pub = eff["published"] or {}
    out = (pub.get("outlook") or {}).get(scenario) or {}
    if eff["serves_transfer"] and pub.get("transfer_model") in out:
        return out[pub["transfer_model"]], pub.get("transfer_label") or "Transfer model", True
    bm = pub.get("baseline_model")
    if bm in out:
        return out[bm], pub.get("baseline_label") or BASELINE_LABEL.get(bm, bm), False
    return None, None, False


# ------------------------------------------------------------------------------------------------ tab 1: overview and governance status (both roles)
def render_overview(D):
    reg = gov.load()
    st.subheader("Overview & Governance Status")
    n_app, n_loc, n_pend = gov.counts(D.ALL, reg)
    a, b, c, d = st.columns(4)
    a.metric("Granaries", len(D.ALL))
    b.metric("✓ Approved Transfer", n_app, help="Granaries whose Detrended Residual Transfer forecast a Model Validator has signed off.")
    c.metric("i Local Baseline", n_loc, help="Everything else is served by the validated season trend / persistence baseline.")
    d.metric("of which pending review", n_pend, help="No sign-off recorded yet: defaults safely to the local baseline.")
    if reg.get("error"):
        st.warning(reg["error"])
    rows = []
    for g in D.ALL:
        e = gov.effective(g, reg)
        ev = (e["entry"] or {}).get("evidence", {})
        rows.append({"Granary": g, "Status": e["badge"], "State": e["status"], "Model served": (e["published"].get("transfer_label") if e["serves_transfer"] else
                                                                                                 (e["published"].get("baseline_label") or "Season trend (local baseline)")) if e["entry"] else "Season trend (local baseline)",
                     "Delta_NT (kg/ha)": ev.get("delta_nt_kg_ha"), "Signed off by": (e["entry"] or {}).get("validator", ""), "Date": ((e["entry"] or {}).get("timestamp", "") or "")[:10]})
    with st.expander("Status of every granary", expanded=role() == ROLE_VAL):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if role() == ROLE_VAL:
        _registry_health(D, reg)
    tab_overview.render(D)


def _registry_health(D, reg):
    with st.container(border=True):
        st.markdown("**Dataset and governance registry health** (Model Validator & Data Steward)")
        files = {"Granary-year table with stage features (N = 70)": "transfer_stage_dataset.csv", "Ten-day driver table": "transfer_decade_features.csv",
                 "Benchmark sweep (Discover)": "benchmark_sweep_pooled.csv"}
        out = []
        for lab, f in files.items():
            p = D.DATA_DIR / f
            n = len(pd.read_csv(p, usecols=[0])) if p.exists() else None
            out.append({"Item": lab, "File": f, "Present": "✓ present" if p.exists() else "✗ missing", "Rows": n})
        st.dataframe(pd.DataFrame(out), hide_index=True, width="stretch")
        ents = reg.get("granaries", {})
        last = max((e.get("timestamp", "") for e in ents.values()), default="")
        st.caption(f"Registry: {gov.DEFAULT_PATH} · {len(ents)} sign-off(s) recorded" + (f" · latest {last}" if last else "") + ". "
                   "A granary with no entry is PENDING_REVIEW and is served by the local baseline.")


# ------------------------------------------------------------------------------------------------ KPKM Page 2: yield history and model accuracy
def _replay(D, g, reg=None):
    """The expanding-window replay for one granary (the calculation the page has always used), returned as data so it can also be compared across granaries."""
    reg = reg if reg is not None else gov.load()
    eff = gov.effective(g, reg)
    hist = D.yh[D.yh.District == g].sort_values("Year")
    pub = eff["published"] or {}
    bt = (pub.get("backtest") or {}).get("forward")
    if bt:
        df = pd.DataFrame(bt)
        served_col = "transfer" if eff["serves_transfer"] and df.get("transfer") is not None and df["transfer"].notna().any() else "baseline"
        served_name = pub.get("transfer_label") if served_col == "transfer" else pub.get("baseline_label")
        cmp_cols = {"persistence": "Persistence (last year)", "season_trend": "Season trend"}
    else:
        df = local_backtest(hist).rename(columns={"season_trend": "baseline"})
        df["season_trend"] = df["baseline"]
        served_col, served_name, cmp_cols = "baseline", "Season trend (local baseline)", {"persistence": "Persistence (last year)"}
    d = df.dropna(subset=[served_col])
    d = d.assign(error=d[served_col] - d.actual)
    return dict(eff=eff, hist=hist, df=df, d=d, served_col=served_col, served_name=served_name, cmp_cols=cmp_cols)


def _miss(d):
    """(MAE, RMSE, RMSE as % of mean actual) or None"""
    if not len(d):
        return None
    mae, rmse = float(d.error.abs().mean()), float(np.sqrt((d.error ** 2).mean()))
    return mae, rmse, 100 * rmse / float(d.actual.mean())


def replay_summary(D):
    """one row per granary, same replay method for all, so the manager can compare how far off forecasts would have been"""
    reg = gov.load()
    rows = []
    for g in D.ALL:
        R = _replay(D, g, reg)
        d, m = R["d"], _miss(R["d"])
        if m is None:
            rows.append(dict(Granary=g, Model="n/a", Seasons=0, MAE=np.nan, RMSE=np.nan, Pct=np.nan, Beats="n/a"))
            continue
        beats = "n/a"
        if "persistence" in d and d.persistence.notna().any() and R["served_col"] != "persistence":
            c = d.dropna(subset=["persistence"])
            beats = "Yes" if (c[R["served_col"]] - c.actual).abs().mean() < (c.persistence - c.actual).abs().mean() else "No"
        rows.append(dict(Granary=g, Model="Approved transfer model" if R["eff"]["serves_transfer"] else "Local baseline (season trend)",
                         Seasons=len(d), MAE=m[0], RMSE=m[1], Pct=m[2], Beats=beats))
    return pd.DataFrame(rows)


def render_replay(D):
    import plotly.graph_objects as go
    from . import explain, portfolio as P
    g = selected_granary()
    R = _replay(D, g)
    eff, hist, df, d, served_col, served_name, cmp_cols = (R[k] for k in ("eff", "hist", "df", "d", "served_col", "served_name", "cmp_cols"))
    explain.page_header("Yield & Model Accuracy",
                        "How this granary's yield has moved, and how far off the forecast would have been if it had been used in past seasons. Use it to decide how much weight to give a forecast.")
    explain.wwsn(
        what="The black line is reported yield (actual). The dashed line is a replay: what the forecast would have said for each past season using only the seasons before it.",
        why="A forecast is only useful if it has been close in the past. The replay measures that honestly, without hindsight.",
        so_what="Small misses relative to yield mean the forecast has been dependable here. Large misses mean treat any forecast as a rough range.",
        next_="Read the accuracy panel, check the comparison across granaries, then go to Page 3 for the outlook.")
    _badge(eff)

    # 1. history + replay
    st.markdown("### 1 · Reported yield and the replayed forecast")
    fig = go.Figure()
    fig.add_scatter(x=hist.Year, y=hist.Yield, mode="lines+markers", name="Reported yield (actual)", line=dict(color="#222", width=3))
    dd = d.dropna(subset=[served_col])
    fig.add_scatter(x=dd.season, y=dd[served_col], mode="lines+markers", name=f"Replay forecast: {served_name} (from earlier years only)", line=dict(color="#2ca02c" if served_col == "transfer" else "#ff7f0e", dash="dash"))
    for k, lab in cmp_cols.items():
        if k in df and df[k].notna().any() and k != served_col:
            fig.add_scatter(x=df.season, y=df[k], mode="lines", name=f"{lab} (simple reference)", line=dict(width=1, dash="dot"), opacity=.6)
    fig.add_vline(x=P.ref_year(D), line_dash="dot", line_color="#555", annotation_text="reference year", annotation_position="top")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Yield (kg/ha)", xaxis=dict(dtick=1), legend=dict(orientation="h", y=-0.22))
    st.plotly_chart(fig, width="stretch", key="replay_chart")
    st.caption("Solid black = what was actually reported. Dashed = a back-test, not a live forecast. Dotted = simple reference forecasts the model has to beat.")

    # 2. accuracy panel
    st.markdown("### 2 · How reliable has the forecast been?")
    m = _miss(d)
    if m is None:
        st.info("Too few seasons are on record to replay a forecast for this granary, so no accuracy figure can be shown. This is missing evidence, not poor performance.")
    else:
        mae, rmse, pct = m
        m1, m2, m3 = st.columns(3)
        m1.metric("Seasons replayed", len(d), help=explain.term("Replay"))
        m2.metric("Average miss (MAE)", f"{mae:,.0f} kg/ha", f"{100 * mae / d.actual.mean():.1f}% of yield", delta_color="off", delta_arrow="off", help=explain.term("MAE"))
        m3.metric("Typical miss (RMSE)", f"{rmse:,.0f} kg/ha", f"{pct:.1f}% of yield", delta_color="off", delta_arrow="off", help=explain.term("RMSE"))
        st.markdown(f"**In plain words:** across {len(d)} replayed seasons the forecast was, on average, **{mae:,.0f} kg/ha** away from the reported yield "
                    f"(about {100 * mae / d.actual.mean():.1f}% of this granary's yield).")
        if "persistence" in d and d.persistence.notna().any() and served_col != "persistence":
            c = d.dropna(subset=["persistence"])
            mp = float((c.persistence - c.actual).abs().mean())
            ms = float((c[served_col] - c.actual).abs().mean())
            st.markdown(f"**Against a simple reference:** over the same {len(c)} seasons, 'same as last year' would have missed by {mp:,.0f} kg/ha on average; the served forecast missed by {ms:,.0f} kg/ha "
                        f"({'better' if ms < mp else 'not better'}).")
        ev = ((eff["entry"] or {}).get("evidence") or {}) if eff["serves_transfer"] else {}
        if eff["serves_transfer"]:
            txt = (f"Verdict under CTS's own criteria: a named Validator approved this transfer model after it beat the simple baselines on past seasons "
                   f"(Delta_NT {ev.get('delta_nt_kg_ha', float('nan')):+.0f} kg/ha over {ev.get('seasons_compared', '?')} seasons). "
                   "Delta_NT measures how much the transfer model's prediction error (RMSE) differed from the best local baseline's error on the same "
                   "past seasons — negative means the transfer model's error was lower in that evaluation. It does not by itself mean the model beat "
                   "'same as last year': the comparator is whichever local baseline performed best. ")
            if ev.get("statistically_supported") is False:
                txt += "With so few seasons the improvement is not statistically supported: read it as 'not worse than the baseline', not as 'proven better'."
        else:
            txt = ("Verdict under CTS's own criteria: no transfer model is approved for this granary, so the forecast is the simple local baseline. "
                   "CTS only promotes a more complex model when it beats these baselines on past seasons and a named Validator signs off. That has not happened here.")
        explain.note(txt + " CTS sets no fixed 'good enough' error figure; judge the typical miss against the size of change you need to detect.")

    # 3. comparison across granaries
    st.markdown("### 3 · How does this compare with the other granaries?")
    S = replay_summary(D)
    if S.Seasons.sum():
        show = S.rename(columns={"Model": "Forecast served", "Seasons": "Seasons replayed", "MAE": "Average miss, MAE (kg/ha)", "RMSE": "Typical miss, RMSE (kg/ha)",
                                 "Pct": "Typical miss (% of yield)", "Beats": "Beats 'same as last year'?"}).sort_values("Typical miss (% of yield)")
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "Average miss, MAE (kg/ha)": st.column_config.NumberColumn(format="%d"), "Typical miss, RMSE (kg/ha)": st.column_config.NumberColumn(format="%d"),
            "Typical miss (% of yield)": st.column_config.ProgressColumn(min_value=0, max_value=float(np.nanmax(S.Pct)) * 1.1, format="%.1f%%")})
        st.caption("Same replay method for every granary, but few seasons each (see 'Seasons replayed'), so small differences mean little. Lower is better.")
    with st.expander("Season-by-season table for this granary"):
        if len(d):
            show = d.rename(columns={"season": "Season", "actual": "Actual (kg/ha)", served_col: "Replay forecast (kg/ha)", "error": "Forecast − actual (kg/ha)"})
            st.dataframe(show[["Season", "Actual (kg/ha)", "Replay forecast (kg/ha)", "Forecast − actual (kg/ha)"]].round(0), hide_index=True, width="stretch")
        st.caption("Replay uses only the past (expanding window). With so few seasons a miss of this size can happen by chance, so read it as the order of magnitude of the error, not a precise accuracy.")
    with st.expander("What do MAE and RMSE mean?"):
        st.markdown(f"- **MAE (average miss):** {explain.term('MAE')}\n- **RMSE (typical miss):** {explain.term('RMSE')}\n- **Baseline:** {explain.term('Baseline')}\n- **Replay:** {explain.term('Replay')}")

    # MADA-01: the descriptive source-granary context (audited data only)
    from . import mada_context
    mada_context.render_pm_section()


# ------------------------------------------------------------------------------------------------ KPKM Page 3: forecast and what-if scenarios
_FAMILY_WORDS = {"Rain_mm": "Rainfall (mm)", "Tmax_C": "Daily maximum temperature (°C)", "Mean_Temp_C": "Mean temperature (°C)", "Solar_MJ": "Sunshine (MJ/m²)",
                 "EVI": "Crop greenness (EVI)", "LSWI": "Canopy / soil wetness (LSWI)", "MNDWI": "Open-water index (MNDWI)", "SAR_VV_dB": "Radar backscatter (dB)"}
_STAGE_WORDS = {"veg": "vegetative stage", "rep": "reproductive stage", "rip": "ripening stage"}


def _friendly_feature(col):
    import re
    m = re.match(r"^C([12])_(.+?)_(veg|rep|rip)$", col)
    if not m:
        return col
    return f"{_FAMILY_WORDS.get(m.group(2), m.group(2))} · {_STAGE_WORDS[m.group(3)]} · season {m.group(1)}"


def render_outlook(D):
    import plotly.graph_objects as go
    from . import explain, portfolio as P
    g = selected_granary()
    reg = gov.load()
    eff = gov.effective(g, reg)
    pub = eff["published"] or {}
    explain.page_header("Forecast & What-If Simulator",
                        "What yield to plan for in the next seasons, how uncertain that is, and, where available, how a dry or wet year would change it.")
    explain.wwsn(
        what="A forecast of yield for coming seasons with an uncertainty range, plus (where a Validator has approved the model) three scenarios: a normal year, an El Niño drought year and a wet monsoon year.",
        why="Procurement, storage and input planning need a realistic range, and an idea of how much a bad-weather year could move it.",
        so_what="Plan around the range, not the single line. The scenarios show sensitivity to weather; they are not weather forecasts and not guarantees.",
        next_="Check the baseline below, compare scenarios if available, then read the limits at the bottom before using any number.")
    _badge(eff)
    hist = D.yh[D.yh.District == g].sort_values("Year")
    last_year = int(hist.Year.max())

    st.markdown("### 1 · The baseline: where the forecast starts")
    b = st.columns(3)
    b[0].metric(f"Last reported yield ({last_year})", explain.kg(float(hist.Yield.iloc[-1])), help="An actual, reported figure. Everything to the right of it in the chart is a forecast.")
    b[1].metric("This granary's own average", explain.kg(float(D.MEAN_YIELD[g])) if g in D.MEAN_YIELD.index else "n/a", help="Average of all reported years for this granary.")
    b[2].metric("Forecast served", "Approved transfer model" if eff["serves_transfer"] else "Local baseline", "Validator signed off" if eff["serves_transfer"] else "season trend, no sign-off", delta_color="off", delta_arrow="off", help=explain.term("Sign-off"))

    st.markdown("### 2 · In-season nowcast (a back-test)")
    nc = pub.get("nowcast") or {}
    if nc:
        rowv = nc.get("transfer") if (eff["serves_transfer"] and nc.get("transfer")) else nc.get("baseline")
        who = pub.get("transfer_label") if (eff["serves_transfer"] and nc.get("transfer")) else pub.get("baseline_label")
        if rowv:
            a, b2, c = st.columns(3)
            a.metric(f"Nowcast for {nc['season']}", f"{rowv['predicted']:,.0f} kg/ha", f"range {rowv['low']:,.0f} to {rowv['high']:,.0f}", delta_color="off", delta_arrow="off")
            if nc.get("actual") is not None:
                b2.metric(f"Reported yield {nc['season']}", f"{nc['actual']:,.0f} kg/ha", f"{rowv['predicted'] - nc['actual']:+,.0f} vs nowcast", delta_color="off", delta_arrow="off")
            c.metric("Model", who)
        explain.note(f"A nowcast is a yield estimate made about 70 days after sowing (heading stage) from satellite features. This one is a back-test for {nc['season']}: that season is over and its yield is known, "
                     f"so it shows how close the nowcast would have been. A live nowcast for the current season needs that season's heading-stage satellite data (satellite data ends {D.AS_OF}).")
    else:
        st.info("No validator-verified nowcast exists for this granary. Only the multi-year outlook below (season trend) is available.")

    st.markdown("### 3 · Outlook and what-if scenarios")
    seasons = list(range(last_year + 1, last_year + 5))
    has_scen = bool(pub.get("outlook")) and eff["serves_transfer"]
    if has_scen:
        scen = st.radio("Scenario (the one thing you can change here)", SCENARIOS, horizontal=True, key="kp_scen",
                        help="Normal: typical conditions. El Niño drought: the dry, hot, bright, low-canopy tail of year-to-year anomalies seen across the granaries in 2018 to 2024. Wet monsoon: the wet tail. "
                             "These are assumptions about what such a year looked like in this data, not weather forecasts.")
        explain.wwsn(what="You can change one thing: the scenario. Each scenario shifts the satellite and weather inputs of the model to what a drier or wetter year looked like in past data, then re-runs the forecast.",
                     why="It shows how sensitive this granary's yield is to a bad-weather year, which helps decide how much buffer to plan.",
                     so_what="The gap between 'Normal' and a scenario is the model's estimate of that weather effect, with all other things equal.",
                     next_="Switch scenarios and watch the line and the table below. Use the gap to size a buffer, not as a prediction.", title="How do the scenarios work?")
        rows, label, is_t = _served(eff, scen)
    else:
        scen = "Normal"
        rows, label, is_t = _served(eff, "Normal") if pub.get("outlook") else (None, None, False)
        if rows is None:
            rows, label = local_outlook(hist, seasons), "Season trend (local baseline)"
        with st.container(border=True):
            st.markdown(f"**What-if scenarios are not available for {g}.**")
            st.write("Scenarios need a Validator-approved transfer model that uses weather and satellite inputs. This granary is served by the local baseline (a season trend from its own yield history), "
                     "which does not use climate inputs, so a dry or wet year would not change the forecast. Showing it would be misleading, so the selector is hidden.")
            ok = [x for x in D.ALL if gov.effective(x, reg)["serves_transfer"]]
            if ok:
                st.caption("Granaries with scenarios available: " + ", ".join(ok))
                c1, c2 = st.columns([1, 3])
                c1.button(f"Switch to {ok[0]}", key="sw_scen", on_click=lambda n=ok[0]: st.session_state.update(_pending_granary=n))
            else:
                st.caption("No granary has an approved transfer model yet.")
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_scatter(x=hist.Year, y=hist.Yield, mode="lines+markers", name="Reported yield (actual)", line=dict(color="#222", width=3))
    fig.add_scatter(x=df.season, y=df.high, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=df.season, y=df.low, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(44,160,44,.18)" if is_t else "rgba(255,127,14,.18)", name="Uncertainty range (simulated)")
    fig.add_scatter(x=df.season, y=df.predicted, mode="lines+markers", name=f"Forecast: {label} · {scen} (simulated)", line=dict(color="#2ca02c" if is_t else "#ff7f0e", width=3, dash="dash"),
                    marker=dict(symbol="diamond"))
    if has_scen:
        for sc in SCENARIOS:
            if sc != scen:
                r2, _, _ = _served(eff, sc)
                if r2:
                    fig.add_scatter(x=[r["season"] for r in r2], y=[r["predicted"] for r in r2], mode="lines", name=f"{sc} (simulated)", line=dict(width=1, dash="dot"), opacity=.7)
    fig.add_vline(x=last_year + 0.5, line_dash="dot", line_color="#555", annotation_text="actual ← | → forecast", annotation_position="top")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=25, b=10), yaxis_title="Yield (kg/ha)", xaxis=dict(dtick=1), legend=dict(orientation="h", y=-0.22))
    st.plotly_chart(fig, width="stretch", key="outlook_chart")
    explain.simulated_notice("Everything dashed or shaded on the right of the line is a model output under assumptions. Only the solid black line is observed.")

    out = df.rename(columns={"season": "Season", "predicted": "Forecast (kg/ha)", "low": "Low (kg/ha)", "high": "High (kg/ha)"})
    out["± range"] = (df.high - df.low) / 2
    actual = hist.set_index("Year").Yield
    out["Status"] = [f"Already reported: {actual[s]:,.0f} kg/ha" if s in actual.index else "Forecast" for s in df.season]
    out["Change on last reported (%)"] = [(p / float(hist.Yield.iloc[-1]) - 1) * 100 for p in df.predicted]
    st.dataframe(out[["Season", "Status", "Forecast (kg/ha)", "Low (kg/ha)", "High (kg/ha)", "± range", "Change on last reported (%)"]].round(1), hide_index=True, width="stretch")
    if any(s in actual.index for s in df.season):
        explain.note("Some outlook years have been reported since this model was published. For those years the 'Forecast' is now a check against the actual figure, not a prediction.")

    if has_scen:
        st.markdown("**Scenarios side by side (forecast, kg/ha)**")
        tab = {}
        for sc in SCENARIOS:
            r2, _, _ = _served(eff, sc)
            if r2:
                tab[sc] = {r["season"]: r["predicted"] for r in r2}
        side = pd.DataFrame(tab)
        if "Normal" in side:
            for sc in SCENARIOS:
                if sc != "Normal" and sc in side:
                    side[f"{sc}: difference from Normal"] = side[sc] - side["Normal"]
        side.index.name = "Season"
        st.dataframe(side.round(0).reset_index(), hide_index=True, width="stretch")
        sh = (pub.get("scenario_shifts") or {}).get(scen) or {}
        if sh:
            with st.expander(f"What the '{scen}' scenario changes in the model inputs"):
                st.dataframe(pd.DataFrame([{"Input (as the model sees it)": _friendly_feature(k), "Shift from this granary's typical value": round(v, 3)} for k, v in sh.items()]), hide_index=True, width="stretch")
                st.caption("Shifts are in each input's own units. They come from the dry or wet tail of year-to-year differences seen across granaries in 2018 to 2024.")
        else:
            st.caption("'Normal' applies no shift: inputs stay at this granary's typical values.")

    st.markdown("### 4 · Limits and assumptions")
    st.markdown(
        "- The uncertainty band comes from errors on a handful of past seasons and widens with distance ahead. It is **not** a guaranteed 80% interval.\n"
        "- Scenarios are **assumptions about what a dry or wet year looked like in past data**. They are not weather forecasts and say nothing about how likely each year is.\n"
        "- Only weather and satellite inputs change between scenarios. Management, prices, policy and pests are held as they were.\n"
        "- The simple outlook in CTS has, in back-tests, been about as accurate as 'same as last year'. A more complex model is shown only where a Validator approved it.\n"
        "- A simulated scenario is not a guaranteed real-world outcome.")


# ------------------------------------------------------------------------------------------------ validator tab 5: sign-off and assurance gate
def render_signoff(D):
    from acts_transfer.publish import build_published
    from . import tab_transfer as T
    st.subheader("Validator Sign-Off & Assurance Gate")
    wf = T._wf()
    reg = gov.load()
    st.caption("Dual-criteria check (Domain Relevance + Delta_NT < 0 against every local/trend baseline). Your decision is written to results/governance_registry.json and is what the KPKM Programme Manager sees.")
    if wf.choice is None or wf.target is None:
        st.info("Run the benchmark first: Tab 3 (audit) and Tab 4 (Train and Evaluate). The gate has nothing to check yet.")
        _history(reg)
        return
    c = wf.choice
    tgt = wf.target.name
    sg = c["safeguard"]
    cand = c["table"][c["table"]["deployable"]] if len(c["table"]) else c["table"]
    if cand.empty:
        st.warning("The Detrended Residual Transfer method was not part of this run, so there is nothing to approve: only methods that are deployable under the methodology can be approved. "
                   "Add it in the strategy sub-tab and train again, or record a rejection to keep the local baseline.")
        cur = gov.effective(wf.target.name, reg)
        st.markdown(f"**Current registry state for {wf.target.name}:** {cur['badge']} ({cur['status']})")
        from . import login
        if login.current_role() == login.ROLE_STEWARD:
            who = login.session_label()
            st.markdown(f"**Signed in:** {who}")
        else:
            who = st.text_input("Validator name", key="so_name")
        note = st.text_area("Sign-off note", key="so_note", height=70)
        if st.button("✗ Reject to local baseline", key="so_reject"):
            _record(wf, D, wf.target.name, "REJECT", who, note, dict(gate_passed=False, model_key=None, model_label="none run", source=wf.source.name, token=c["token"]))
        _history(reg)
        return
    r = cand.sort_values("Delta_NT (RMSE)").iloc[0]
    kg = float(getattr(wf.bundle, "y_to_kg", 1.0))
    st.markdown(f"**Target:** {tgt} · **Source:** {wf.source.name} · **Method under review:** {T._lbl(r['method'])} · **Validation:** {T.primary_label(c)}")
    a, b = st.columns(2)
    with a.container(border=True):
        st.markdown("**Criterion 1 · Domain relevance**")
        st.markdown(("✓ Compatible agro-climatic calendar regime" if r["Criterion 1 domain relevance"] else "✗ Not compatible"))
        st.caption("The source pool contains no granary flagged by the divergence screen (KETARA, domain AUC 0.93 to 0.97, Northeast Monsoon calendar)." if r["Criterion 1 domain relevance"]
                   else (sg.get("domain_reason") or "A source granary is flagged by the divergence screen."))
    with b.container(border=True):
        st.markdown("**Criterion 2 · Baseline pass (Delta_NT < 0)**")
        st.markdown(("✓ Pass: " if r["Criterion 2 baseline pass"] else "✗ Not passed: ") + f"Delta_NT = {r['Delta_NT (RMSE)'] * kg:+.0f} kg/ha against {T._lbl(r['Delta_NT baseline'])}")
        cr = r["RMSE vs all baselines (common seasons)"]
        rows = [{"Model": T._lbl(k), "RMSE (kg/ha)": v * kg, "": "← transfer" if k == r["method"] else ("← hardest local baseline" if k == r["Delta_NT baseline"] else "")} for k, v in cr.items()]
        st.dataframe(pd.DataFrame(rows).round(0), hide_index=True, width="stretch")
        st.caption(f"RMSE over the {int(r['seasons compared'])} held-out seasons common to the transfer model and all three baselines (the season trend needs 3 training years, so it is scored on fewer seasons).")
    ev_floor = r[f"at least {wf.run_cfg.min_test_seasons} common seasons"]
    gate = bool(r["gate passed"])
    if gate and not ev_floor:
        gate = False
    (st.success if gate else st.error)(("Gate PASSED: the transfer model may be approved." if gate else "Gate FAILED: the transfer model cannot be approved; the local baseline stays active."))
    if gate and not r["statistically supported"]:
        st.warning("The gate passed on the point estimate, but the evidence is weak: with this few held-out seasons the improvement is not statistically supported. Record that in your note.")
    cur = gov.effective(tgt, reg)
    st.markdown(f"**Current registry state for {tgt}:** {cur['badge']} ({cur['status']})" + (f" · signed off by {cur['entry']['validator']} on {cur['entry']['timestamp'][:10]}" if cur["entry"] else " · no sign-off recorded"))
    with st.container(border=True):
        c1, c2 = st.columns([1, 2])
        from . import login
        if login.current_role() == login.ROLE_STEWARD:
            who = login.session_label()
            c1.markdown(f"**Signed in:** {who}")
        else:
            who = c1.text_input("Validator name", key="so_name")
        note = c2.text_area("Sign-off note (evidence reviewed, caveats)", key="so_note", height=90)
        b1, b2, b3 = st.columns(3)
        evidence = dict(gate_passed=gate, model_key=r["method"], model_label=T._lbl(r["method"]), delta_nt=float(r["Delta_NT (RMSE)"]), delta_nt_kg_ha=float(r["Delta_NT (RMSE)"] * kg),
                        baseline=r["Delta_NT baseline"], domain_ok=bool(r["Criterion 1 domain relevance"]), seasons_compared=int(r["seasons compared"]), source=wf.source.name,
                        validation=T.primary_label(c), statistically_supported=bool(r["statistically supported"]), token=c["token"], rmse_common_kg_ha={k: float(v * kg) for k, v in cr.items()})
        if b1.button("✓ Approve transfer model", key="so_approve", disabled=not gate, type="primary"):
            _record(wf, D, tgt, "APPROVE", who, note, evidence)
        if b2.button("✗ Reject to local baseline", key="so_reject"):
            _record(wf, D, tgt, "REJECT", who, note, evidence)
        if b3.button("↩ Reset to pending review", key="so_reset"):
            gov.clear(tgt)
            st.rerun()
    if st.session_state.pop("so_done", None):
        st.success(st.session_state.pop("so_msg", "Recorded."))
    _history(reg)


def _record(wf, D, tgt, decision, who, note, evidence):
    from acts_transfer.publish import build_published
    from . import tab_transfer as T
    from . import login
    # a Data Steward's approval never touches the Programme Manager's decision log, and vice versa;
    # the sign-off gate is recorded only under a signed-in Data Steward (or, for backwards
    # compatibility when login is disabled, a typed name — but then it is still not automatic)
    if login.current_user() and login.current_role() != login.ROLE_STEWARD:
        st.error("Only the Model Validator & Data Steward can record model sign-off decisions. Sign in "
                 "with a Data Steward account.")
        return
    if not (who or "").strip():
        st.error("Enter the validator's name: a sign-off is a named, recorded decision.")
        return
    got = T._data(D)
    try:
        pub = build_published(wf, got[0], tgt) if got else {}
        e = gov.record_signoff(tgt, decision, who, note, evidence, pub)
    except ValueError as ex:
        st.error(str(ex))
        return
    st.session_state["so_done"], st.session_state["so_msg"] = True, f"Recorded: {tgt} is now {e['status']}. The KPKM views will serve " + ("the verified transfer model." if e["status"] == gov.APPROVED else "the local baseline.")
    st.rerun()


def _history(reg):
    ents = reg.get("granaries", {})
    if ents:
        with st.expander("Registry contents"):
            st.dataframe(pd.DataFrame([{"Granary": k, "State": v["status"], "Validator": v.get("validator"), "Date": v.get("timestamp"), "Model": (v.get("evidence") or {}).get("model_label"),
                                        "Delta_NT (kg/ha)": (v.get("evidence") or {}).get("delta_nt_kg_ha"), "Note": v.get("note")} for k, v in ents.items()]), hide_index=True, width="stretch")
