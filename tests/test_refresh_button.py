"""The background refresh machinery: lock files, the background process, and the reload of the in-memory results.
The manual 'Refresh this granary' / 'Reload cached results' buttons are RETIRED (Data Steward ingestion runs the full 9-granary AutoML), so `render_refresh_controls` shows nothing
to the user. The last tests of this file check that it renders no button and no message, never raises, and still reloads the in-memory results once when a run has finished."""
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dashboard import tab_transfer as tt


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """lock directory in tmp, and a stand-in for precompute_automl.py that records its arguments and takes ~1.5 s"""
    script = tmp_path / "fake_precompute.py"
    script.write_text("import os, sys, time, pathlib\npathlib.Path(sys.argv[0]).with_suffix('.args').write_text(' '.join(sys.argv[1:]))\ntime.sleep(1.5)\nprint('fake refresh log line')\nsys.exit(int(os.environ.get('FAKE_RC', '0')))\n", encoding="utf-8")
    monkeypatch.setattr(tt, "_REFRESH_LOCK_DIR", tmp_path / "locks")
    monkeypatch.setattr(tt, "_REFRESH_SCRIPT", script)
    monkeypatch.setattr(tt, "_ROOT", tmp_path)
    monkeypatch.setattr(tt, "_REFRESH_PROCS", {})
    monkeypatch.setattr(tt, "_REFRESH_DONE", {})
    monkeypatch.setattr(tt, "_REFRESH_CLEARED", {})
    monkeypatch.delenv("FAKE_RC", raising=False)
    return script


def test_lock_file_name_is_filesystem_safe():
    assert tt._granary_lock_file("IADA Barat Laut/Selangor: 1").name == "IADA_Barat_Laut_Selangor__1.pid"
    assert tt._granary_lock_file("KADA").parent == tt._REFRESH_LOCK_DIR


def test_the_real_script_and_the_granary_option_exist():
    src = (ROOT / "pipeline" / "precompute_automl.py").read_text(encoding="utf-8")
    assert tt._REFRESH_SCRIPT == ROOT / "pipeline" / "precompute_automl.py" and tt._REFRESH_SCRIPT.exists()
    assert '"--only"' in src and '"--force"' in src                                          # the two options the button passes


def test_a_dead_pid_lock_is_not_refreshing_and_is_removed(sandbox):
    lock = tt._granary_lock_file("KADA")
    lock.parent.mkdir(parents=True)
    lock.write_text("999999999", encoding="utf-8")                                           # no such process
    assert tt._is_granary_refreshing("KADA") is False and not lock.exists()
    lock.write_text("not a pid", encoding="utf-8")
    assert tt._is_granary_refreshing("KADA") is False and not lock.exists()
    assert tt._is_granary_refreshing("never started") is False


def test_start_runs_the_script_for_this_granary_only_and_a_finished_run_is_not_a_zombie(sandbox):
    g = "IADA Rompin"
    tt._start_background_granary_refresh(g)
    assert tt._is_granary_refreshing(g) is True
    assert int(tt._granary_lock_file(g).read_text()) == tt._REFRESH_PROCS[g].pid
    pid_before = tt._REFRESH_PROCS[g].pid
    tt._start_background_granary_refresh(g)                                                  # a second click while running starts nothing
    assert tt._REFRESH_PROCS[g].pid == pid_before
    deadline = time.time() + 20
    while tt._is_granary_refreshing(g) and time.time() < deadline:
        time.sleep(0.2)
    assert tt._is_granary_refreshing(g) is False                                             # the child exited and was reaped: the button comes back
    assert not tt._granary_lock_file(g).exists()
    assert sandbox.with_suffix(".args").read_text() == "--only IADA Rompin --force"            # this granary only, recomputed even if current
    assert not tt._is_granary_refreshing("KADA")                                             # another granary is unaffected


@pytest.mark.skipif(os.name == "nt", reason="uses /proc")
def test_a_zombie_from_an_earlier_server_process_does_not_count_as_running(sandbox):
    import subprocess
    p = subprocess.Popen([sys.executable, "-c", "pass"])                                     # exits at once; not waited for, so it becomes a zombie
    deadline = time.time() + 10
    while time.time() < deadline and Path(f"/proc/{p.pid}/status").exists() and "Z" not in Path(f"/proc/{p.pid}/status").read_text().split("State:")[1].split("\n")[0]:
        time.sleep(0.05)
    lock = tt._granary_lock_file("KADA")
    lock.parent.mkdir(parents=True)
    lock.write_text(str(p.pid), encoding="utf-8")                                            # a lock left by a process this module no longer holds a handle for
    assert tt._is_granary_refreshing("KADA") is False
    p.wait()


# ---------------------------------------------------------------------------------------------------- the page notices a finished refresh by itself
G = "IADA Rompin"


def _page(seed: bool = True):
    """a page that renders the (retired, button-less) controls; `seed` fills the in-memory result copies with 'old' once, so a reload can be seen removing them"""
    from streamlit.testing.v1 import AppTest
    src = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import streamlit as st
from dashboard import tab_transfer as tt
if {seed!r} and "seeded" not in st.session_state:
    st.session_state["seeded"] = True
    for k in tt._AUTOML_SESSION_KEYS:
        st.session_state[k] = "old"
tt.render_refresh_controls({G!r})
"""
    return AppTest.from_string(src, default_timeout=60)


def _wait_until_finished():
    deadline = time.time() + 20
    while tt._REFRESH_PROCS.get(G) is not None and tt._REFRESH_PROCS[G].poll() is None and time.time() < deadline:
        time.sleep(0.1)


@pytest.fixture
def reloads(monkeypatch):
    calls = []
    orig = tt._reload_cached_results
    monkeypatch.setattr(tt, "_reload_cached_results", lambda: (calls.append(1), orig())[1])
    return calls


def test_the_exit_code_of_a_finished_run_is_recorded(sandbox, monkeypatch):
    tt._start_background_granary_refresh(G)
    _wait_until_finished()
    assert tt._is_granary_refreshing(G) is False and tt._REFRESH_DONE[G][1] == 0
    monkeypatch.setenv("FAKE_RC", "3")
    tt._start_background_granary_refresh(G)
    _wait_until_finished()
    assert tt._is_granary_refreshing(G) is False and tt._REFRESH_DONE[G][1] == 3


def test_the_shared_cache_is_reloaded_once_per_run_even_when_nobody_was_watching(sandbox, reloads):
    tt._start_background_granary_refresh(G)
    _wait_until_finished()
    tt._is_granary_refreshing(G)                                                             # the run ended while no browser had the page open
    a = _page().run()                                                              # the first visitor afterwards triggers the one reload ...
    assert len(reloads) == 1 and not a.success                                               # ... without being told about a run they did not start
    b = _page().run()                                                              # a second visitor: nothing more to do
    assert len(reloads) == 1 and not b.success


def test_the_poll_interval_is_a_few_seconds():
    assert 1 <= tt._REFRESH_POLL_SECONDS <= 10


# ---------------------------------------------------------------------------------------------------- the retired controls: a no-op for the user
def _nothing_is_shown(at):
    return not at.exception and not at.button and not at.info and not at.success and not at.warning and not at.error and not at.markdown and not at.caption


def test_render_refresh_controls_renders_no_manual_refresh_buttons_and_raises_nothing(sandbox):
    at = _page(seed=False).run()
    assert not at.exception
    assert [b.label for b in at.button] == [] and _nothing_is_shown(at)           # neither 'Refresh this granary' nor 'Reload cached results'


def test_the_retired_controls_leave_the_results_in_memory_alone_when_no_run_has_finished(sandbox, reloads):
    at = _page().run()
    assert _nothing_is_shown(at) and len(reloads) == 0
    assert all(at.session_state[k] == "old" for k in tt._AUTOML_SESSION_KEYS if k in at.session_state)       # nothing was dropped, nobody clicked anything
    at.run()                                                                       # a second run of the same page: still nothing
    assert _nothing_is_shown(at) and len(reloads) == 0


def test_a_finished_background_run_reloads_the_results_once_and_still_shows_nothing(sandbox, reloads):
    tt._start_background_granary_refresh(G)
    _wait_until_finished()
    tt._is_granary_refreshing(G)                                                   # the run is over and recorded
    at = _page().run()
    assert _nothing_is_shown(at) and len(reloads) == 1                            # one reload ...
    assert not any(k in at.session_state for k in tt._AUTOML_SESSION_KEYS)        # ... and the old in-memory copies are gone, so the next run reads the new file
    at.run()
    assert _nothing_is_shown(at) and len(reloads) == 1                            # ... and only one


def test_a_failed_background_run_does_not_reload_the_results_and_does_not_break_the_page(sandbox, reloads, monkeypatch):
    monkeypatch.setenv("FAKE_RC", "3")
    tt._start_background_granary_refresh(G)
    _wait_until_finished()
    tt._is_granary_refreshing(G)
    at = _page().run()
    assert _nothing_is_shown(at) and len(reloads) == 0                            # the earlier results stay
    assert all(at.session_state[k] == "old" for k in tt._AUTOML_SESSION_KEYS if k in at.session_state)


def test_reload_cached_results_clears_every_in_memory_copy_of_the_results():
    from streamlit.testing.v1 import AppTest
    src = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import streamlit as st
from dashboard import tab_transfer as tt
if "seeded" not in st.session_state:
    st.session_state["seeded"] = True
    for k in tt._AUTOML_SESSION_KEYS:
        st.session_state[k] = "old"
    st.session_state["tl_extra"] = "old"
else:
    tt._reload_cached_results()
'''
    at = AppTest.from_string(src, default_timeout=60).run()
    assert not at.exception and all(at.session_state[k] == "old" for k in tt._AUTOML_SESSION_KEYS)
    at.run()
    assert not at.exception
    assert not any(k in at.session_state for k in tt._AUTOML_SESSION_KEYS) and "tl_extra" not in at.session_state


def test_the_full_nine_granary_automl_run_is_the_refresh_path_now():
    import inspect
    src = inspect.getsource(tt._run_full_automl_with_progress)
    assert "_REFRESH_SCRIPT" in src and '"--force"' in src                         # Data Steward ingestion runs pipeline/precompute_automl.py --force for every granary
    assert tt._REFRESH_SCRIPT.name == "precompute_automl.py"
