"""The Programme Manager redesign (supervisor feedback): the all-granary overview, the honest status rules that replace the old
'Satellite screening status' dropdown, missing-data handling, and the four pages staying connected to one granary and one reference year.

Run: python -m pytest tests/test_overview_redesign.py -q
"""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")
from dashboard import bridge, portfolio as P  # noqa: E402

DATA = ROOT / "data"
needs_data = pytest.mark.skipif(not (DATA / "transfer_stage_dataset.csv").exists(), reason="needs the project data")
LEAK = re.compile(r"\b(nan|None|NaT|unknown|999 days)\b")


# ------------------------------------------------------------------------------------------------ a tiny synthetic project, so each rule is pinned exactly
def _fake(tmp_path, rows, cond=None):
    """rows: (granary, year, yield, z, change_pct, jump, optical). Returns a stand-in for the loaded data object."""
    yh = pd.DataFrame([dict(District=g, Year=y, Yield=v, Yield_z=z, Change_pct=c, Flag_large_jump=j, Shares_series_with=np.nan) for g, y, v, z, c, j, _ in rows])
    pd.DataFrame([dict(District=g, Year=y, Yield_kg_ha=v, Optical_Valid_Fraction=o) for g, y, v, _, _, _, o in rows]).to_csv(tmp_path / "transfer_stage_dataset.csv", index=False)
    names = sorted({r[0] for r in rows})
    cond = cond if cond is not None else pd.DataFrame(columns=["District", "Recent_status", "As_of", "Last_NDVI"])
    return SimpleNamespace(yh=yh, DATA_DIR=tmp_path, ALL=names, LAST_YEAR=int(yh.Year.max()), cond=cond, MEAN_YIELD=yh.groupby("District").Yield.mean(),
                           districts=pd.DataFrame(dict(District=names, Latitude=4.0, Longitude=101.0)))


def _level(tmp_path, **kw):
    base = dict(g="G", year=2025, y=4000.0, z=0.0, chg=1.0, jump=False, opt=0.9)
    base.update(kw)
    D = _fake(tmp_path, [(base["g"], base["year"], base["y"], base["z"], base["chg"], base["jump"], base["opt"])], kw.get("cond"))
    return P.assess(D, base["year"]).iloc[0]


def test_a_yield_well_below_the_granarys_own_average_is_priority_review(tmp_path):
    assert _level(tmp_path, z=-0.80).Level == "review"
    assert _level(tmp_path, z=-0.75).Level == "review"                       # the boundary is the screening threshold CTS already used
    assert _level(tmp_path, z=-0.74).Level == "routine"


def test_a_high_yield_is_not_a_problem_on_its_own(tmp_path):
    assert _level(tmp_path, z=1.9).Level == "routine"


def test_a_20_percent_jump_means_verify_the_data_not_a_crop_problem(tmp_path):
    r = _level(tmp_path, z=1.0, chg=27.0, jump=True)
    assert r.Level == "data" and any(x[1] == "jump" for x in r.Reasons)


def test_few_clear_satellite_windows_means_data_to_verify(tmp_path):
    assert _level(tmp_path, opt=0.30).Level == "data"
    assert _level(tmp_path, opt=0.45).Level == "routine"                     # exactly at the threshold is sufficient


def test_priority_review_outranks_data_to_verify(tmp_path):
    r = _level(tmp_path, z=-1.5, opt=0.2, jump=True, chg=-25.0)
    assert r.Level == "review" and {x[1] for x in r.Reasons} >= {"yield_low", "jump", "opt_low"}


def test_a_missing_yield_is_data_to_verify_never_zero_or_routine(tmp_path):
    r = _level(tmp_path, y=np.nan, z=np.nan, chg=np.nan)
    assert r.Level == "data" and np.isnan(r.Yield) and any(x[1] == "no_yield" for x in r.Reasons)


def test_the_satellite_check_is_applied_to_the_latest_year_only_never_to_history(tmp_path):
    cond = pd.DataFrame([dict(District="G", Recent_status="behind", As_of="2025-12-17", Last_NDVI=0.4)])
    D = _fake(tmp_path, [("G", 2024, 4000.0, 0.0, 1.0, False, 0.9), ("G", 2025, 4000.0, 0.0, 1.0, False, 0.9)], cond)
    old, new = P.assess(D, 2024).iloc[0], P.assess(D, 2025).iloc[0]
    assert not P.has(old.Crop) and old.Level == "routine"                    # the old map showed today's status against every historical year
    assert new.Crop == "behind" and new.Level == "review"


def test_an_ahead_reading_asks_to_confirm_planting_dates_it_is_not_good_news(tmp_path):
    cond = pd.DataFrame([dict(District="G", Recent_status="ahead", As_of=np.nan, Last_NDVI=np.nan)])
    r = _level(tmp_path, cond=cond)
    assert r.Level == "data" and any(x[1] == "crop_ahead" for x in r.Reasons) and not P.has(r.Crop_date)


def test_nothing_is_ever_classified_critical():
    assert all(lvl in P.LEVEL_KIND and P.LEVEL_KIND[lvl] != "critical" for lvl in P.LEVEL_ORDER)


def test_has_treats_pandas_missing_values_as_missing():
    for bad in (None, np.nan, "nan", "", "NaT", pd.NA if hasattr(pd, "NA") else None):
        assert not P.has(bad)
    assert P.has("2025-12-17") and P.has("on track")


# ------------------------------------------------------------------------------------------------ against the real project data
@pytest.fixture(scope="module")
def D():
    from dashboard.data import load
    return load()


@needs_data
def test_every_granary_appears_exactly_once_for_every_reference_year(D):
    for y in P.ref_years(D):
        t = P.assess(D, y)
        assert sorted(t.Granary) == D.ALL and t.Level.isin(P.LEVEL_ORDER).all()


@needs_data
def test_no_status_filter_option_is_dead_across_the_years(D):
    """the old dropdown offered 6 options; 3 could never match anything. Every option offered now occurs in the real data."""
    seen = set()
    for y in P.ref_years(D):
        seen |= set(P.assess(D, y).Level)
    assert seen == {"review", "data", "routine"}


@needs_data
def test_status_always_agrees_with_its_reasons(D):
    for y in P.ref_years(D):
        for r in P.assess(D, y).itertuples():
            kinds = {x[0] for x in r.Reasons}
            assert (r.Level == "review") == ("review" in kinds)
            assert (r.Level == "data") == ("review" not in kinds and "data" in kinds)
            assert (r.Level == "routine") == (not kinds)


@needs_data
def test_the_overview_yield_is_the_reported_yield_unchanged(D):
    t = P.assess(D, D.LAST_YEAR).set_index("Granary")
    ref = D.yh[D.yh.Year == D.LAST_YEAR].set_index("District")
    assert (t.Yield == ref.Yield.reindex(t.index)).all() and np.allclose(t.Yield_z, ref.Yield_z.reindex(t.index))


@needs_data
def test_missing_satellite_data_is_stated_as_missing_not_shown_as_a_number(D):
    for g in D.ALL:
        c = bridge.build_case(D, g, today="2026-12-15")
        text = " ".join(bridge.summary_text(D, c) + [e[1] for e in bridge.evidence(D, c)] + c["conf_reasons"] + [a[3] for a in bridge.interventions(c, D.irules)])
        if not c.get("date_known", True):
            assert "999" not in text and "as of unknown" not in text.lower(), g
        if not c.get("has_ndvi", True):
            assert "0.00" not in text, g


@needs_data
def test_the_rules_and_their_text_are_unchanged_by_the_redesign(D):
    assert list(D.irules.rule_id) == [f"R{i:02d}" for i in range(1, 22)] and set(D.irules.review_status) == {"DRAFT"}
    assert bridge.DATA_RULE_IDS <= set(D.irules.rule_id)


@needs_data
def test_replay_summary_uses_the_same_calculation_for_every_granary(D):
    from dashboard import tab_governance as G
    S = G.replay_summary(D)
    assert sorted(S.Granary) == D.ALL and (S.Seasons > 0).all()
    assert (S.RMSE >= S.MAE - 1e-9).all()                                    # RMSE can never be smaller than MAE
    g = D.ALL[0]
    d = G._replay(D, g)["d"]
    assert abs(float(d.error.abs().mean()) - float(S.set_index("Granary").MAE[g])) < 1e-9


# ------------------------------------------------------------------------------------------------ the app itself
def _app(page, granary=None, year=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
    at.session_state["nav_mode"] = "KPKM Programme Manager"
    at.session_state["kpkm_page_idx"] = page
    if granary:
        at.session_state["granary"] = granary
    if year:
        at.session_state["ref_year"] = year
    return at.run()


def _all_text(at):
    out = [m.value for m in at.markdown] + [c.value for c in at.caption]
    for m in at.metric:
        out += [str(m.value), str(m.delta)]
    for d in at.dataframe:
        out += list(d.value.astype(str).values.ravel())
    return out


@needs_data
def test_the_manager_lands_on_the_overview_and_can_investigate_one_granary_and_come_back():
    at = _app(-1)
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Granaries covered" in labels and any("Needs attention" in x for x in labels)
    at.session_state["ov_pick"] = "KADA"                                      # P1: rows are selected in the table; the picker is state
    at.run()
    next(b for b in at.button if b.label.startswith("Investigate")).click().run()
    assert not at.exception and at.session_state["granary"] == "KADA" and at.session_state["kpkm_page_idx"] == 0
    assert any("Investigating:" in m.value and "KADA" in m.value for m in at.markdown)          # the user always knows which granary
    next(b for b in at.button if b.label.startswith("← All-granary")).click().run()
    assert not at.exception and at.session_state["kpkm_page_idx"] == -1


@needs_data
def test_the_overview_shows_every_granary_and_has_no_status_or_state_filter():
    at = _app(-1)
    assert not at.exception
    assert not [m.label for m in at.multiselect]                              # the status and state filters are gone: nothing can hide a granary
    table = at.dataframe[0].value
    assert len(table) > 0 and table.Granary.is_unique                         # every granary appears, exactly once


@needs_data
def test_the_reference_year_is_shared_between_the_overview_and_the_map():
    at = _app(-1, year=2020)
    assert next(b for b in at.selectbox if b.label == "Reference Year").value == 2020
    at.session_state["kpkm_page_idx"] = 0
    at.run()
    assert not at.exception and next(b for b in at.selectbox if b.label == "Reference Year").value == 2020


@needs_data
@pytest.mark.parametrize("year", [2017, 2020, 2025])
def test_no_missing_value_leaks_into_the_overview_or_the_map_in_any_year(year):
    for page in (-1, 0):
        at = _app(page, year=year)
        assert not at.exception
        bad = [t[:80] for t in _all_text(at) if LEAK.search(t)]
        assert not bad, (page, year, bad[:3])


@needs_data
@pytest.mark.parametrize("granary", ["IADA Barat Laut Selangor", "KADA", "MADA"])
@pytest.mark.parametrize("page", [0, 1, 2, 3])
def test_every_page_renders_for_an_approved_and_an_unapproved_granary(page, granary):
    at = _app(page, granary)
    assert not at.exception, [e.value[:200] for e in at.exception]
    assert any("Investigating:" in m.value and granary in m.value for m in at.markdown)


@needs_data
def test_the_scenario_selector_appears_only_where_a_validator_approved_the_model():
    approved, other = _app(2, "IADA Barat Laut Selangor"), _app(2, "KADA")
    assert [r.label for r in approved.radio if "Scenario" in r.label]
    assert not [r.label for r in other.radio if "Scenario" in r.label]
    assert any("not available for KADA" in m.value for m in other.markdown)                       # and the page says why, instead of hiding it silently


@needs_data
def test_the_action_plan_shows_rules_evidence_and_the_need_for_human_approval_without_pressing_a_button():
    at = _app(3, "MADA")
    t = " ".join(m.value for m in at.markdown)
    assert "Rule R07" in t and "not yet approved by KPKM" in t and "Crop and field actions" in t and "Data and verification checks" in t
    assert "has not verified any field condition" in t
    assert not any("Nothing is shown until you press the button" in c.value for c in at.caption)


@needs_data
def test_page_1_is_granary_specific_with_no_filters():
    at = _app(0)
    assert not at.exception
    labels = [m.label for m in at.multiselect]
    assert not labels                                                        # no status filter; the State box is gone as well
    g = at.session_state["granary"]
    md = " ".join(m.value for m in at.markdown)
    assert any("Investigating:" in m.value and g in m.value for m in at.markdown)   # the banner always names the granary
    assert not next((b for b in at.selectbox if b.label == "State"), None)    # no state filter: nothing can hide a granary
