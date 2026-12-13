"""The map page keeps the State box and the selected granary in step: the page opens on the selected granary's state; choosing a state moves the selection to the first granary of that
state (unless the selected granary is already in it); 'All States' moves nothing; a newly selected granary narrows the map to its state; and the map zooms to the chosen state."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from dashboard import tab_map  # noqa: E402

needs_data = pytest.mark.skipif(not (ROOT / "data" / "transfer_stage_dataset.csv").exists(), reason="project data not present")

POINTS = pd.DataFrame({"District": ["A", "B", "C"], "Latitude": [3.5, 6.0, np.nan], "Longitude": [101.1, 102.3, 103.0]})


def test_the_map_zooms_to_the_fields_of_the_chosen_state_and_keeps_the_default_view_for_all_states():
    assert tab_map._view_points(POINTS, "All States", False) is None                          # nothing chosen: the default view
    assert tab_map._view_points(POINTS.iloc[:1], "Selangor", False) == [[3.5, 101.1]]          # a state: zoom to its fields
    assert tab_map._view_points(POINTS, "Kelantan", False) == [[3.5, 101.1], [6.0, 102.3]]     # a field without a position is skipped
    assert tab_map._view_points(POINTS, "All States", True) == [[3.5, 101.1], [6.0, 102.3]]    # after 'Show all mapped fields': fit them all
    assert tab_map._view_points(POINTS.iloc[0:0], "Selangor", False) is None                   # nothing to show
    assert tab_map._view_points(POINTS.iloc[2:], "Selangor", False) is None                    # only fields without a position


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)


def _select(at, granary):
    """change the selected granary the way the sync sees it. (The sidebar box has no key, so its identity changes with its index and AppTest drops every second simulated click;
    in a browser each click is delivered.)"""
    at.session_state["granary"] = granary
    return at.run()


def _map_page():
    """the KPKM map page, opened on its default granary (IADA Barat Laut Selangor, state Selangor)"""
    at = _app()
    at.session_state["nav_mode"] = "KPKM Programme Manager"
    at.session_state["kpkm_page_idx"] = 0
    return at.run()


def _state_box(at):
    return next(b for b in at.selectbox if b.label == "State")


def _first_granary_of(state):
    """the first granary of a state in the order the map table lists them (the data order)"""
    d = pd.read_csv(ROOT / "data" / "transfer_stage_dataset.csv")
    d = d[d.Year == d.Year.max()]
    return next(g for g in d.District if tab_map.GRANARY_META[g]["state"] == state)


@needs_data
def test_choosing_a_state_moves_the_selection_to_the_first_granary_of_that_state():
    at = _map_page()
    assert not at.exception and _state_box(at).value == "Selangor" and at.session_state["granary"] == "IADA Barat Laut Selangor"    # opened on the selected granary's state
    for state in ("Perak", "Kelantan", "Pahang", "Kedah & Perlis", "Terengganu"):
        _state_box(at).select(state).run()
        assert not at.exception
        g = at.session_state["granary"]
        assert tab_map.GRANARY_META[g]["state"] == state == _state_box(at).value, state                # the granary now belongs to the chosen state ...
        assert g == _first_granary_of(state), state                                                      # ... and it is the first one the map table lists for it


@needs_data
def test_a_state_that_already_holds_the_selected_granary_leaves_the_selection_alone():
    at = _map_page()
    _select(at, "KADA")                                                                                  # Kelantan also holds IADA Kemasin Semerak, which is listed first
    assert _state_box(at).value == "Kelantan" and at.session_state["granary"] == "KADA"
    _state_box(at).select("Kelantan").run()
    assert not at.exception and at.session_state["granary"] == "KADA"                                    # not reset to the state's first granary


@needs_data
def test_widening_to_all_states_keeps_the_granary_and_is_not_undone_until_the_granary_changes():
    at = _map_page()
    keep = at.session_state["granary"]
    _state_box(at).select("All States").run()                                                            # the State box (or 'Show all mapped fields')
    assert not at.exception and _state_box(at).value == "All States" and at.session_state["granary"] == keep    # state -> granary moves nothing for 'All States'
    at.run()
    assert _state_box(at).value == "All States" and at.session_state["granary"] == keep                  # same granary: the page leaves the wide view alone
    _select(at, "KADA")                                                                                  # a new granary: the map narrows to its state again
    assert _state_box(at).value == "Kelantan"


@needs_data
def test_the_map_page_shows_only_the_relevant_state_for_the_selected_granary():
    at = _app()
    at.session_state["nav_mode"] = "KPKM Programme Manager"
    at.session_state["kpkm_page_idx"] = 0
    at.run()
    assert not at.exception
    state_box = next(b for b in at.selectbox if b.label == "State")
    assert state_box.value == "Selangor" and "All States" in state_box.options
    _select(at, "KADA")
    assert not at.exception
    assert next(b for b in at.selectbox if b.label == "State").value == "Kelantan"
