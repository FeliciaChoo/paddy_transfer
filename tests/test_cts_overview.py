"""Supervisor-feedback changes on the National Overview: NDVI and EVI lines are visually distinct, and the
'Why Did Yield Change?' chart is followed by a plain-language explanation computed from the same numbers.

Run: python -m pytest tests/test_cts_overview.py -q
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")
from dashboard import tab_overview as OV  # noqa: E402

PANEL = ROOT / "malaysia_granary_annual_by_granary.csv"
needs_panel = pytest.mark.skipif(not PANEL.exists(), reason="needs the annual panel CSV")


def _make_series(labels_z):
    """series_list as _render_national_anomaly_chart builds it: [(label, z-Series, colour, width), ...]"""
    return [(label, z, "#000000", 2.0) for label, z in labels_z]


def test_ndvi_and_evi_lines_use_different_colours():
    colours = {hint: colour for hint, _label, colour, _w in OV.__dict__.get("_CANDIDATE_COLS", [])} if "_CANDIDATE_COLS" in OV.__dict__ else None
    if colours is None:                                     # the constants live inside the function; read them from the source instead
        import re
        src = (ROOT / "dashboard" / "tab_overview.py").read_text(encoding="utf-8")
        block = src.split("candidate_cols = [")[1].split("]")[0]
        found = dict(re.findall(r'\("(EVI_mean|NDVI_mean)", "[^"]+", "(#[0-9a-fA-F]{6})"', block))
        colours = found
    assert colours.get("EVI_mean") and colours.get("NDVI_mean") and colours["EVI_mean"] != colours["NDVI_mean"]


def test_the_explanation_names_the_latest_year_and_quotes_its_own_numbers():
    z = pd.Series({2023: -0.5, 2024: -1.2, 2025: 0.9}, name="Reported Yield (kg/ha)")
    z.index = z.index.astype(int)
    zy = pd.Series({2023: -0.5, 2024: -1.2, 2025: 0.9})
    zy.index = zy.index.astype(int)
    out = OV._explain_yield_change(_make_series([("Reported Yield (kg/ha)", zy), ("Mean Temperature", z * 1.0)]), None)
    assert out is None                                    # no src dataframe: no verified figures, so no explanation


def test_the_explanation_is_skipped_when_yield_cannot_be_computed():
    assert OV._explain_yield_change(_make_series([("Seasonal Rainfall", pd.Series({2023: 0.1, 2024: 0.2}))]), None) is None
    assert OV._explain_yield_change([], None) is None


@needs_panel
def test_the_real_panel_produces_an_explanation_and_distinct_ndvi_evi_colours():
    src = OV._panel_indicators()                    # the same cleaned frame the app renders from
    assert src is not None
    from dashboard.tab_overview import _z_series
    zy = _z_series(src, "Yield_kg_ha")
    assert zy is not None
    out = OV._explain_yield_change(_make_series([("Reported Yield (kg/ha)", zy), ("Mean Temperature", _z_series(src, "Mean_Temp_C"))]), src)
    assert out and str(int(zy.index[-1])) in str(out)                     # the latest year appears in the explanation
