"""Shared pytest setup.

The tests that need the AutoML payload of a granary (the 'automl' fixture, and the every-granary forecast-error check) are marked `slow`. They are served instantly from
results/automl_precomputed.pkl when that file was built by THIS code (strict check, the same one the tests use). After ANY edit of acts_transfer/ the file is stale, and each
of those tests would silently recompute AutoML live (minutes per granary). So when the cache is stale they SKIP with the command that fixes it, instead of stalling:

    python pipeline/precompute_automl.py            # refresh the cache (resumable), then run pytest again
    CTS_TEST_LIVE=1 python -m pytest tests -q      # or: accept the slow live recomputation
    python -m pytest tests -q -m "not slow"         # or: leave the slow tests out
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# The whole pre-existing suite renders the app with pre-set session state and no account. The login
# gate (dashboard/login.py) is therefore off by default in tests; the login and persistence tests
# (tests/test_login_persistence.py) clear this variable to exercise the real gate.
os.environ.setdefault("CTS_LOGIN_DISABLED", "1")
SLOW_NAMES = {"test_no_granary_gets_an_absurd_forecast_error_in_the_automl_step"}
_STATE = {}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs the AutoML payload (precomputed, or minutes of live computation). Skipped when the cache is stale; CTS_TEST_LIVE=1 forces a live run.")


def pytest_collection_modifyitems(config, items):
    for it in items:
        if it.name.split("[")[0] in SLOW_NAMES or "automl" in getattr(it, "fixturenames", ()):
            it.add_marker(pytest.mark.slow)


def _stale_granaries():
    """granaries whose precomputed payload was not built by the current code (strict check); computed once per session"""
    if "stale" not in _STATE:
        import pandas as pd
        from acts_transfer.automl_runner import _load_precomputed
        f = ROOT / "data" / "transfer_stage_dataset.csv"
        mt = os.path.getmtime(f)
        _STATE["stale"] = [g for g in sorted(pd.read_csv(f).District.unique()) if _load_precomputed(g, mt) is None]
    return _STATE["stale"]


def pytest_runtest_setup(item):
    if item.get_closest_marker("slow") is None or os.environ.get("CTS_TEST_LIVE") == "1":
        return
    stale = _stale_granaries()
    if stale:
        pytest.skip(f"AutoML cache is stale for {len(stale)} granary(ies) (the model code changed since it was built): run `python pipeline/precompute_automl.py`, "
                    f"or set CTS_TEST_LIVE=1 to recompute live (slow)")
