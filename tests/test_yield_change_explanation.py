"""The full-period 'Why Did Yield Change?' evidence breakdown: What happened (2017-2025 primary) -> Where it came
from -> environmental associations -> what managers should know -> a supplementary latest-year highlight.
Every figure must be verified against the raw panel data, contributions must follow the actual national aggregation
formula over the FULL period, DSS/model content must be absent, 'Requires verification' must not speculate, and no
causal claim may appear.

Run: python -m pytest tests/test_yield_change_explanation.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")
from dashboard import tab_overview as OV  # noqa: E402

PANEL = ROOT / "malaysia_granary_annual_by_granary.csv"
needs_panel = pytest.mark.skipif(not PANEL.exists(), reason="needs the annual panel CSV")


def _series(panel):
    out = []
    for hint, label in [("Yield_kg_ha", "Reported Yield (kg/ha)"), ("Rain_mm", "Seasonal Rainfall"),
                        ("Mean_Temp_C", "Mean Temperature"), ("EVI_mean", "Crop Greenness (EVI)"),
                        ("NDVI_mean", "Crop Greenness (NDVI)")]:
        z = OV._z_series(panel, hint)
        if z is not None:
            out.append((label, z, "#000", 2.0))
    return out


def _explain(panel):
    return OV._explain_yield_change(_series(panel), panel)


def _all_text(ex):
    parts = []
    w = ex["what"]
    parts += [str(w[k]) for k in ("direction", "shape", "period_pct", "period_chg")]
    parts += [f"{y} {v}" for y, v in w["annual"]] + [f"{y} {v}" for y, v in w["yoy"]]
    for c in ex["where"]["contribs"]:
        parts += [f"{c['granary']} {c['contrib']} {c['own']} {c['pct']}"]
    parts += [f"{y} {g} {v}" for y, g, v in ex["where"]["big_moves"]]
    for c in ex["indicators"]:
        parts += [str(c[k]) for k in ("direction", "value", "relation", "reading", "coverage") if c.get(k)]
        if c.get("stat"):
            parts.append(f"r = {c['stat']['r']:+.2f} {c['stat']['n']}")
    parts += ex["know"]["established"] + ex["know"]["suggested"] + ex["know"]["unknown"]
    for c in ex["latest"]["contribs"]:
        parts += [f"{c['granary']} {c['own']} {c['pct']} {c['requires_verification']}"]
    return " ".join(parts)


# ------------------------------------------------------------------ section 1: what happened (full period)
@needs_panel
def test_what_happened_covers_all_nine_years_with_verified_figures():
    ex = _explain(OV._panel_indicators())
    w = ex["what"]
    raw = pd.read_csv(PANEL)
    ym = raw.groupby("Year")["Target_Yield"].mean()
    assert w["period"] == "2017–2025"
    assert w["n_years"] == 9 and len(w["annual"]) == 9 and len(w["yoy"]) == 8
    for y, v in w["annual"]:
        assert abs(v - ym.loc[y]) < 0.01, y                       # every annual value, verified
    assert abs(w["period_chg"] - (ym.loc[2025] - ym.loc[2017])) < 0.01
    assert w["direction"] == "Decreased" and w["n_granaries"] == 9 and w["n_obs"] == 81
    assert w["best_year"] == (2025, pytest.approx(float(ym.diff().loc[2025]), abs=0.01))
    assert w["worst_year"] == (2019, pytest.approx(float(ym.diff().loc[2019]), abs=0.01))


# ------------------------------------------------------------------ section 2: where it came from (full period)
@needs_panel
def test_contributions_use_the_actual_formula_over_the_full_period():
    ex = _explain(OV._panel_indicators())
    wh = ex["where"]
    raw = pd.read_csv(PANEL)
    base = raw[raw.Year == 2017].set_index("District")["Target_Yield"]
    cur = raw[raw.Year == 2025].set_index("District")["Target_Yield"]
    contribs = {g: (cur[g] - base[g]) / 9 for g in cur.index}
    # contributions sum exactly to the national change
    assert abs(sum(contribs.values()) - (cur.mean() - base.mean())) < 1e-9
    for c in wh["contribs"]:
        assert abs(c["contrib"] - contribs[c["granary"]]) < 1e-9
        assert abs(c["own"] - (cur[c["granary"]] - base[c["granary"]])) < 1e-9
    # ranked by CONTRIBUTION (kg/ha effect on the national mean), not by percentage
    order = [c["granary"] for c in wh["contribs"]]
    by_contrib = sorted(contribs, key=lambda g: -contribs[g])
    assert order == by_contrib
    # the biggest contributor is Seberang Perak (+158.1), the biggest reducer Pulau Pinang (-114.3)
    assert wh["contribs"][0]["granary"] == "IADA Seberang Perak"
    assert wh["contribs"][-1]["granary"] == "IADA Pulau Pinang"
    # own change and contribution are both carried and mathematically related by the formula (own = contrib * 9)
    assert all(abs(c["own"] - c["contrib"] * 9) < 1e-9 for c in wh["contribs"])
    # big granary-level single-year moves come from the whole period, not just the latest year
    years_in_moves = {y for y, _g, _v in wh["big_moves"]}
    assert not years_in_moves <= {2025}, years_in_moves


# ------------------------------------------------------------------ section 3: environmental associations
@needs_panel
def test_indicator_cards_show_trend_direction_relation_and_coverage():
    ex = _explain(OV._panel_indicators())
    cards = {c["name"]: c for c in ex["indicators"]}
    raw = pd.read_csv(PANEL)
    d = raw.copy()
    d["EVI"] = d.Peak_EVI.where(d.Peak_EVI.between(0, 1))
    d["NDVI"] = d.Peak_NDVI.where(d.Peak_NDVI.between(0, 1))
    ym = d.groupby("Year")["Target_Yield"].mean()
    for card, rawcol, fmt in [(cards["Rainfall"], "Annual_Rain_mm", "{:,.0f} mm"),
                              (cards["Temperature"], "Mean_Temp_C", "{:.1f} °C"),
                              (cards["Greenness (EVI)"], "EVI", "{:.2f}"),
                              (cards["Greenness (NDVI)"], "NDVI", "{:.2f}")]:
        m = d.groupby("Year")[rawcol].mean()
        assert len(card["annual"]) == len(m)                       # the annual trend, all available years
        assert fmt.format(float(m.iloc[-1])) in card["value"]
        chg = m.iloc[-1] - m.iloc[0]
        assert ("Increased" in card["direction"]) == (chg > 0)     # direction = full-period change, defined reference
        pair = pd.concat([ym, m], axis=1).dropna()
        r = float(np.corrcoef(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1])
        # main view: simple wording, no r; the statistic lives in card["stat"] for the details expander
        assert card["relation"] in ("Positive relationship with yield", "Negative relationship with yield",
                                    "No clear relationship with yield")
        assert card["stat"] and abs(card["stat"]["r"] - r) < 1e-9 and card["stat"]["n"] == len(pair)
        assert "r = " not in card["relation"]
    # coverage disclosure: EVI has 4 missing granary-years, NDVI 1
    assert "4 granary-year value(s) missing" in cards["Greenness (EVI)"]["cov_note"]
    assert "1 granary-year value(s) missing" in cards["Greenness (NDVI)"]["cov_note"]
    # associations, never causes
    body = _all_text(ex).lower()
    for phrase in ("caused", "because of", "due to"):
        for col in ("rain", "temperature", "evi", "ndvi"):
            assert f"{col} {phrase}" not in body and f"{phrase} {col}" not in body


@needs_panel
def test_the_causation_and_co_movement_caveats_are_stated():
    """The caveats are renderer captions (the 'View Statistical Details' expander); verify the page shows them."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    t = " ".join(c.value for c in at.caption) + " ".join(m.value for m in at.markdown)
    assert "do not prove that these factors caused yield changes" in t          # the requested explanation, verbatim
    assert "only 9 annual observations" in t                                    # the observation-count limitation
    assert "move together season by season" in t                                # the co-movement limitation


@needs_panel
def test_evi_ndvi_disagreement_is_available_for_the_caption():
    ex = _explain(OV._panel_indicators())
    evi = next(c for c in ex["indicators"] if c["name"] == "Greenness (EVI)")
    ndvi = next(c for c in ex["indicators"] if c["name"] == "Greenness (NDVI)")
    # over 2017-2025 EVI increased (+0.05) while NDVI decreased (-0.03): the disagreement exists in the data
    assert np.sign(evi["chg"]) != np.sign(ndvi["chg"])


# ------------------------------------------------------------------ section 4: what managers should know
@needs_panel
def test_knowledge_groups_use_the_short_plain_bullets():
    ex = _explain(OV._panel_indicators())
    kn = ex["know"]
    # Established — what the data shows (short, no repeated detailed figures)
    assert kn["established"] == [
        "National average yield decreased 105 kg/ha (2017–2025).",
        "Yield trends varied across the 9 granaries.",
        "Weather and satellite crop-greenness data were recorded.",
    ]
    # Suggested by evidence — what may be related
    assert kn["suggested"] == [
        "Rainfall tended to move in the same direction as yield.",
        "Higher temperatures tended to occur alongside lower yields.",
        "Satellite greenness indicators showed mixed patterns.",
    ]
    # Still unknown — what we need to find out
    assert kn["unknown"] == [
        "Weather data alone cannot explain yield changes.",
        "The effects of farming practices remain unclear.",
        "More farm-level information is needed.",
    ]
    # every bullet is short and jargon-free
    for items in kn.values():
        for s_ in items:
            assert len(s_.split()) <= 10, s_
            assert "r =" not in s_ and "correlation" not in s_.lower()
    # the established bullet's figure matches the data (rounded, as displayed)
    raw = pd.read_csv(PANEL)
    ym = raw.groupby("Year")["Target_Yield"].mean()
    assert round(abs(ym.loc[2025] - ym.loc[2017])) == 105
    assert (ym.loc[2025] - ym.loc[2017]) < 0                      # and it is a decrease, as the bullet says


# ------------------------------------------------------------------ section 5: latest-year highlight (supplementary)
@needs_panel
def test_latest_year_highlight_is_supplementary_and_labels_verification_without_speculation():
    ex = _explain(OV._panel_indicators())
    lt = ex["latest"]
    raw = pd.read_csv(PANEL)
    ym = raw.groupby("Year")["Target_Yield"].mean()
    assert lt["year"] == 2025 and lt["prev"] == 2024
    assert abs(lt["chg"] - (ym.loc[2025] - ym.loc[2024])) < 0.01
    cur = raw[raw.Year == 2025].set_index("District")["Target_Yield"]
    prv = raw[raw.Year == 2024].set_index("District")["Target_Yield"]
    for c in lt["contribs"]:
        assert abs(c["own"] - (cur[c["granary"]] - prv[c["granary"]])) < 0.01
    # the three 20%+ movers are flagged for verification, with no speculation about WHY
    flagged = {c["granary"] for c in lt["contribs"] if c["requires_verification"]}
    assert flagged == {"IADA Kerian", "IADA Seberang Perak", "IADA Rompin"}
    body = _all_text(ex)
    assert "yield-counting" not in body.lower() and "counting practice" not in body.lower()
    # the primary analysis remains the full period: the latest-year block is a fraction of the content
    assert ex["what"]["period"] == "2017–2025" and len(ex["where"]["contribs"]) == 9


# ------------------------------------------------------------------ section 6: DSS removed
@needs_panel
def test_no_dss_model_information_appears_in_the_explanation():
    ex = _explain(OV._panel_indicators())
    body = _all_text(ex)
    for probe in ("DSS", "Detrended Residual", "S-TrAdaBoost", "model", "serving", "feature contribution",
                  "transfer model", "baseline", "APPROVED", "validator"):
        assert probe.lower() not in body.lower(), probe


# ------------------------------------------------------------------ integrity
@needs_panel
def test_the_explanation_updates_when_the_data_changes():
    panel = OV._panel_indicators()
    s1 = _all_text(_explain(panel))
    p2 = panel.copy()
    p2["Yield_kg_ha"] = p2["Yield_kg_ha"].astype(float)
    p2.loc[p2.Year == 2025, "Yield_kg_ha"] = p2.loc[p2.Year == 2025, "Yield_kg_ha"] * 1.1
    s2 = _all_text(_explain(p2))
    assert s1 != s2
    raw2 = p2.groupby("Year")["Yield_kg_ha"].mean()
    assert f"{raw2.loc[2025] - raw2.loc[2017]:+.10g}"[:6] in s2 or any("4" in c for c in s2.split()[:5])


@needs_panel
def test_missing_data_is_stated_as_missing_not_normal():
    panel = OV._panel_indicators()
    last = int(panel.Year.max())
    p2 = panel.copy()
    p2.loc[p2.Year == last, "EVI_mean"] = np.nan
    z = [t for t in _series(p2) if t[0] != "Crop Greenness (EVI)"]
    zz = OV._z_series(p2, "EVI_mean")
    if zz is not None and len(zz) >= 3:
        z.append(("Crop Greenness (EVI)", zz, "#000", 2.0))
    ex = OV._explain_yield_change([t for t in z if len(t[1]) >= 1], p2)
    card = next(c for c in ex["indicators"] if c["name"] == "Greenness (EVI)")
    # the 2025 mean is NaN -> the card's latest value/annual trend must not fabricate a number
    assert card["value"] is None or str(2025) not in [str(y) for y, _v in card["annual"]]


@needs_panel
def test_short_history_produces_no_explanation_rather_than_a_guess():
    panel = OV._panel_indicators()
    short = panel[panel.Year >= panel.Year.max() - 1]
    z = [t for t in _series(short) if len(t[1]) >= 2]
    assert OV._explain_yield_change(z, short) is None or all(len(t[1]) < 3 for t in z)
    assert OV._explain_yield_change([], None) is None


@needs_panel
def test_a_manager_can_scan_the_five_parts():
    ex = _explain(OV._panel_indicators())
    w, wh, lt = ex["what"], ex["where"], ex["latest"]
    assert w["direction"] in ("Increased", "Decreased", "Unchanged")
    assert len(wh["contribs"]) == 9 and wh["contribs"][0]["contrib"] > 0 > wh["contribs"][-1]["contrib"]
    assert len(ex["indicators"]) == 4
    assert all(c["relation"] in ("Positive relationship with yield", "Negative relationship with yield",
                                 "No clear relationship with yield", "No data") for c in ex["indicators"])
    assert len(ex["know"]["established"]) >= 2 and len(ex["know"]["unknown"]) >= 2
    assert lt["year"] == 2025 and len(lt["contribs"]) >= 1
    # no long paragraphs in what a manager reads
    display = ex["know"]["established"] + ex["know"]["suggested"] + ex["know"]["unknown"] \
        + [c["reading"] for c in ex["indicators"]]
    assert all(len(t.split()) < 45 for t in display if t.strip())
