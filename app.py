"""
app.py  --  Cross-Farm Transfer System (CTS), PACE V10. Entry point only: every page lives in dashboard/.

    pip install -r requirements.txt
    streamlit run app.py
"""
import streamlit as st
import streamlit.components.v1 as components

import pandas as pd

from acts_transfer.automl_runner import run_full_automl_for_granary
from dashboard import explain, portfolio, tab_advisory, tab_map, tab_overview, tab_reliability, tab_transfer, tab_yield
from dashboard.data import load
from dashboard.tab_governance import ROLE_KPKM, ROLE_VAL
from dashboard.ui import inject_gemini_sidebar_css, render_gemini_nav_item

st.set_page_config(page_title="Cross-Farm Transfer System (CTS)", layout="wide")

from dashboard import login

_GRANARY_STATE_LOOKUP = {
    "MADA": "Kedah & Perlis",
    "IADA Pulau Pinang": "Pulau Pinang",
    "IADA Kerian": "Perak",
    "IADA Seberang Perak": "Perak",
    "IADA Barat Laut Selangor": "Selangor",
    "KADA": "Kelantan",
    "IADA Kemasin Semerak": "Kelantan",
    "KETARA": "Terengganu",
    "IADA KETARA": "Terengganu",
    "IADA Pekan": "Pahang",
    "IADA Rompin": "Pahang",
}


def apply_botanical_theme():
    """Warm ivory and botanical olive-lime palette with distinct #E7ECE0 KPI cards and equal-height row frames."""
    st.markdown(
        """
        <style>
        .stApp { background-color: #F7F8F3; color: #0B2117; }
        section[data-testid="stSidebar"] { background-color: #0B2117; border-right: 1px solid #1E3F30; }
        .sb-tagline { color: #F7F8F3; font-size: 14px; font-weight: 600; line-height: 1.4; margin-bottom: 0.75rem; }
        .sb-section { color: #94A89E; font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; margin: 0.5rem 0 0.25rem 0; }

        /* Select boxes keep light surface with dark text */
        section[data-testid="stSidebar"] [data-baseweb="select"] * { color: #0B2117 !important; font-size: 13px !important; }

        /* Role summary footer card */
        .sb-role-box { background: #122E21; border: 1px solid #264B39; border-radius: 10px; padding: 14px; margin-top: 0.75rem; }
        .sb-role-title { color: #9FCE34; font-size: 10.5px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 5px; }
        .sb-role-desc { color: #DCE3D3; font-size: 12px; line-height: 1.45; margin-bottom: 8px; }
        .sb-role-footer { color: #8CA398; font-size: 9.5px; letter-spacing: 0.06em; text-transform: uppercase; }

        /* Force every horizontal column block and child wrapper to stretch equally */
        div[data-testid="stHorizontalBlock"] {
            align-items: stretch !important;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            display: flex !important;
            flex-direction: column !important;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] > div {
            flex: 1 1 auto !important;
            display: flex !important;
            flex-direction: column !important;
        }

        /* Sage-tinted KPI card design (#E7ECE0) with uniform height */
        div[data-testid="stMetric"] {
            background-color: #E7ECE0 !important;
            border: 1px solid #C8D4BC !important;
            border-radius: 14px !important;
            padding: 16px 18px !important;
            min-height: 124px !important;
            height: 100% !important;
            box-sizing: border-box !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: space-between !important;
            box-shadow: 0 2px 8px rgba(11, 33, 23, 0.04) !important;
        }
        div[data-testid="stMetricLabel"] {
            color: #0B2117 !important;
            font-size: 13px !important;
            font-weight: 700 !important;
        }
        div[data-testid="stMetricValue"] {
            color: #769D18 !important;
            font-size: 25px !important;
            font-weight: 800 !important;
            line-height: 1.2 !important;
        }

        /* Primary action buttons: light green with dark text for readability on every page */
        section[data-testid="stMain"] div.stButton > button {
            background-color: #DCEFC2;
            color: #0B2117 !important;
            font-weight: 700;
            border: 1px solid #9DB387;
            border-radius: 10px;
            padding: 0.65rem 1.2rem;
            transition: 0.2s ease;
        }
        section[data-testid="stMain"] div.stButton > button:hover {
            background-color: #C9E49A;
            border-color: #769D18;
            color: #0B2117 !important;
        }
        section[data-testid="stMain"] div.stButton > button:disabled {
            background-color: #DCE3D3;
            color: #6B7A70 !important;
        }

        /* Bottom workspace cards: equal-height flex cards that never clip or overlap buttons */
        .pace-card {
            background: #FFFFFF;
            border: 1px solid #C8D4BC;
            border-radius: 16px;
            padding: 20px 22px;
            margin-bottom: 14px;
            min-height: 250px;
            height: 100%;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 2px 10px rgba(11, 33, 23, 0.04);
        }
        .pace-card h4 {
            margin: 0 0 10px 0 !important;
            line-height: 1.3 !important;
        }
        .pace-card p {
            margin: 0 0 12px 0 !important;
            line-height: 1.45 !important;
        }
        .pace-card ul {
            margin: auto 0 0 0 !important;
            padding-left: 1.2rem !important;
        }
        .pace-card li {
            margin-bottom: 4px !important;
            line-height: 1.4 !important;
        }

        /* Remove the empty space above the sidebar title */
        section[data-testid="stSidebar"] > div:first-child { padding-top: 0.5rem !important; }
        [data-testid="stSidebarHeader"] { padding-top: 0.5rem !important; padding-bottom: 0rem !important;
            margin-bottom: -1rem !important; height: auto !important; min-height: 0 !important; }
        [data-testid="stSidebarContent"] { padding-top: 0rem !important; }
        [data-testid="stSidebarUserContent"] { padding-top: 0rem !important; }
        [data-testid="stSidebarHeader"] { position: relative; z-index: 2; }  /* title must not cover << */
        /* Keep the collapse arrow and sidebar note readable on the dark background */
        [data-testid="stSidebarCollapseButton"] { visibility: visible !important; }
        [data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"] span { color: #DCE3D3 !important; }
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #B6C6BC !important; }
        /* KPI cards: wrap instead of cutting text off */
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] div, [data-testid="stMetricLabel"] p,
        div[data-testid="stMetricValue"] *, div[data-testid="stMetricDelta"] * {
            white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
        div[data-testid="stMetricValue"] { font-size: 21px !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    inject_gemini_sidebar_css()


def _sync_sidebar_granary(D):
    cur = st.session_state.get("granary")
    prev = st.session_state.get("_last_synced_granary")
    if cur and cur != prev:
        for k in ["tl_bundle", "tl_assessment", "tl_eval_results", "tl_choice", "tl_all_donor_ranking", "automl_summary"]:
            st.session_state.pop(k, None)
        st.session_state["_last_synced_granary"] = cur


# ----------------------------------------------------------------------
# Public front page / authentication flow
# ----------------------------------------------------------------------
def _request_auth(action, workspace=None):
    """Route an unauthenticated visitor to login or sign-up. `workspace` is the protected
    workspace the visitor asked for, so the login page can explain what it unlocks."""
    st.session_state["auth_action"] = action
    if workspace:
        st.session_state["auth_workspace"] = workspace
    st.session_state["scroll_top"] = True
    st.rerun()


def _render_auth_or_public(D):
    """The National Overview is the PUBLIC front page: an unauthenticated visitor sees the
    existing hub (rendered by the normal routing below, with public-safe behaviour). Auth pages
    replace it only while auth_action is set: a standalone login page (shown when the visitor
    selected a protected workspace) or the sign-up page."""
    if st.session_state.get("auth_action") == "signup":
        login.render_signup_page()
        st.stop()
    if st.session_state.get("auth_action") == "login" and login.current_user() is None:
        login.render_login_page()
        st.stop()
    if st.session_state.get("auth_action") == "login":
        st.session_state["auth_action"] = None     # signed in since the action was set: proceed


apply_botanical_theme()
explain.inject_css()
D = load()

# Navigation state shared by the public hub and the protected workspaces
OVERVIEW_MODE = "Overview · National Yield & Health"
WORKSPACE_ROLES = [
    "KPKM Programme Manager",
    "Model Validator & Data Steward",
]
VALID_MODES = {OVERVIEW_MODE, *WORKSPACE_ROLES}

st.session_state.setdefault("nav_mode", OVERVIEW_MODE)
if st.session_state["nav_mode"] in ("Overview", "Overview · Summary & Model Status") or st.session_state["nav_mode"] not in VALID_MODES:
    st.session_state["nav_mode"] = OVERVIEW_MODE

# An unauthenticated visitor may browse the public National Overview; the two protected
# workspaces are closed to them. (All auth routing is bypassed when CTS_LOGIN_DISABLED=1,
# as in the pre-existing test suite, which pre-sets session state instead.)
if not login.disabled():
    _u = login.current_user()
    if _u is None and st.session_state["nav_mode"] != OVERVIEW_MODE:
        # direct navigation into a protected workspace without signing in: bounce to the
        # public overview and ask for credentials there
        st.session_state["nav_mode"] = OVERVIEW_MODE
        st.session_state["auth_workspace"] = None
    _render_auth_or_public(D)

if "_pending_granary" in st.session_state:
    st.session_state["granary"] = st.session_state.pop("_pending_granary")

if "_pending_granary" in st.session_state:
    st.session_state["granary"] = st.session_state.pop("_pending_granary")

if st.session_state.get("granary") not in D.ALL:
    st.session_state["granary"] = "IADA Barat Laut Selangor" if "IADA Barat Laut Selangor" in D.ALL else D.ALL[0]

st.session_state.setdefault("kpkm_page_idx", -1)          # -1 = the All-Granary Overview (the Programme Manager starts there); 0-3 = Pages 1-4
st.session_state.setdefault("validator_step", 0)          # 0 = the Start Here landing; 1-4 = the four tasks
st.session_state.setdefault("_last_synced_granary", st.session_state["granary"])
st.session_state.setdefault("scroll_top", False)

if st.session_state["scroll_top"]:
    components.html("<script>const d=window.parent.document;const e=d.querySelector('section[data-testid=\"stMain\"]')||d.querySelector('section.main');if(e){e.scrollTo(0,0);}</script>", height=0)
    st.session_state["scroll_top"] = False

VALIDATOR_STEPS = [
    "Start Here",
    "1 · Check Data Quality",
    "2 · Check Granary Suitability",
    "3 · Review Model Performance",
    "4 · Review Validation & Sign-Off",
    "Data & Model Health",
]
STEP_TITLES = {
    2: "2 · Check Granary Suitability",
    3: "3 · Review Model Performance",
    4: "4 · Review Validation & Sign-Off",
}

# The five workspaces of the operational flow: Monitor -> Identify -> Recommend -> Review (+ administration).
# The old page labels map 1:1 onto the existing pages, so no routing or data logic changes.
# Numbering is unique across the sidebar: the overview is the unnumbered 'Start Here' entry, so the
# analytical pages keep 1–4 with no duplicate '1 ·'.
WORKSPACE_OVERVIEW = "Start Here"
WORKSPACE_PAGE1 = "1 · Granary Field Map"
WORKSPACE_YIELD = "2 · Yield and Performance"
WORKSPACE_SCENARIO = "3 · Scenario Simulation"
WORKSPACE_REVIEW = "4 · Officer Review and Action"
WORKSPACE_TECH = "5 · Technical Administration & Model Validation"
WORKSPACE_ITEMS = [WORKSPACE_OVERVIEW, WORKSPACE_YIELD, WORKSPACE_SCENARIO, WORKSPACE_REVIEW, WORKSPACE_TECH]

_WORKSPACE_TO_PAGE = {WORKSPACE_OVERVIEW: -1, WORKSPACE_YIELD: 1, WORKSPACE_SCENARIO: 2, WORKSPACE_REVIEW: 3}

# ----------------------------------------------------------------------
# Sidebar Navigation
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sb-tagline">Cross-Farm Transfer<br>System (CTS)</div>', unsafe_allow_html=True)

    _authenticated = login.current_user() is not None or login.disabled()

    if _authenticated and not login.disabled():
        # compact enterprise account menu: initials + name, popover with account info + Sign Out
        login.render_account_menu()
    elif not login.disabled():
        # public visitor: sign-in entry points replace the workspace selector — choosing a
        # workspace is what asks for credentials (never a way to gain its permissions)
        st.markdown('<div class="sb-section">Public access</div>', unsafe_allow_html=True)
        st.caption("You are viewing the public National Overview. Choose a workspace to sign in.")

    if render_gemini_nav_item(
        OVERVIEW_MODE,
        key="nav_ov",
        active=(st.session_state["nav_mode"] == OVERVIEW_MODE),
    ):
        st.session_state["nav_mode"] = OVERVIEW_MODE
        st.session_state["scroll_top"] = True
        st.rerun()

    if _authenticated:
        st.session_state["granary"] = st.selectbox(
            "Granary under investigation",
            D.ALL,
            help="Pages 1 to 4 all follow this granary. You can also choose one by clicking a marker on a map or a row in the overview.",
            index=D.ALL.index(st.session_state["granary"]),
        )
        _sync_sidebar_granary(D)

    cur_mode = st.session_state["nav_mode"]
    # the workspace follows the signed-in role: a Programme Manager cannot open the Data Steward's
    # workspace and vice versa (the role comes from the authenticated account, not a dropdown)
    role_now = login.current_role()
    role_ws = login.role_label(role_now)
    allowed = WORKSPACE_ROLES if role_ws is None else [role_ws]
    st.markdown('<div class="sb-section">Workspace</div>', unsafe_allow_html=True)
    if role_now is None:
        # public visitor: picking a workspace asks for credentials first (the role comes only
        # from the account after sign-in, so this can never grant workspace permissions)
        if st.button(WORKSPACE_ROLES[0], key="ws_pick_pm", width="stretch"):
            _request_auth("login", WORKSPACE_ROLES[0])
        if st.button(WORKSPACE_ROLES[1], key="ws_pick_val", width="stretch"):
            _request_auth("login", WORKSPACE_ROLES[1])
    else:
        # the role locks the WORKSPACE choice, never the shared National Overview: a signed-in
        # user may always browse OVERVIEW_MODE (the public monitoring page stays accessible)
        chosen_role = cur_mode if (cur_mode == OVERVIEW_MODE or cur_mode in allowed) else allowed[0]
        if chosen_role != cur_mode:
            st.session_state["nav_mode"] = chosen_role
            st.session_state["scroll_top"] = True
            st.rerun()
        st.markdown(
            f'<div style="color:#DCE3D3;font-size:13px;margin:4px 0 6px 0;">{chosen_role} · '
            f'set by the signed-in account</div>', unsafe_allow_html=True)

    mode = st.session_state["nav_mode"]

    if mode == "KPKM Programme Manager" and _authenticated:
        # the five workspaces follow the operational flow: Monitor -> Identify -> Recommend -> Review
        active_page = st.session_state["kpkm_page_idx"]
        active_ws = WORKSPACE_OVERVIEW if active_page == -1 else next(
            (ws for ws, pg in _WORKSPACE_TO_PAGE.items() if pg == active_page), WORKSPACE_OVERVIEW)
        st.markdown('<div class="sb-section">WORKSPACES · MONITOR → IDENTIFY → RECOMMEND → REVIEW</div>', unsafe_allow_html=True)
        if render_gemini_nav_item(
            WORKSPACE_OVERVIEW,
            key="nav_kpkm_ov",
            active=(active_page == -1),
        ):
            st.session_state["kpkm_page_idx"] = -1
            st.session_state["scroll_top"] = True
            st.rerun()
        if render_gemini_nav_item(
            WORKSPACE_PAGE1,
            key="nav_kpkm_0",
            active=(active_page == 0),
        ):
            st.session_state["kpkm_page_idx"] = 0
            st.session_state["scroll_top"] = True
            st.rerun()
        for ws, pg in ((WORKSPACE_YIELD, 1), (WORKSPACE_SCENARIO, 2), (WORKSPACE_REVIEW, 3)):
            if render_gemini_nav_item(
                ws,
                key=f"nav_kpkm_{pg}",
                active=(active_page == pg),
            ):
                st.session_state["kpkm_page_idx"] = pg
                st.session_state["kpkm_log_route"] = False
                st.session_state["scroll_top"] = True
                st.rerun()
        # B-2 (approved): a direct sidebar route to the existing Decision Log & Follow-up — the
        # same authoritative Page 4 functionality and tracker store, NOT a second implementation.
        # It routes to Page 4 with the log section opened (the deep-link flag) and remembers the
        # route so the sidebar state stays truthful while the user is there.
        if render_gemini_nav_item(
            "4b · Decision Log & Follow-Up",
            key="nav_kpkm_log",
            active=(active_page == 3 and bool(st.session_state.get("kpkm_log_route"))),
        ):
            st.session_state["kpkm_page_idx"] = 3
            st.session_state["kpkm_log_route"] = True
            st.session_state["advisory_auto_open"] = True
            st.session_state["scroll_top"] = True
            st.rerun()
        role_title, role_desc = "PROGRAMME MANAGER", "Monitor national performance, investigate one granary, check prediction reliability, explore scenarios, and review recommended actions."

    elif mode == "Model Validator & Data Steward" and _authenticated:
        st.markdown('<div class="sb-section">STEPS</div>', unsafe_allow_html=True)
        # zero-based: VALIDATOR_STEPS[0] is the Start Here landing (validator_step 0); tasks 1-4 map 1:1
        # to their labels. The old start=1 enumeration shifted every sidebar destination one page on.
        for s_idx, label in enumerate(VALIDATOR_STEPS):
            if render_gemini_nav_item(
                label,
                key=f"nav_val_{s_idx}",
                active=(st.session_state["validator_step"] == s_idx),
            ):
                st.session_state["validator_step"] = s_idx
                st.session_state["scroll_top"] = True
                st.rerun()
        role_title, role_desc = "MODEL VALIDATOR & STEWARD", "Verify data quality, test forecast accuracy, and publish approved models."

    else:
        role_title, role_desc = "NATIONAL OVERVIEW", f"Big-picture yield, weather drivers, and model readiness across all {len(D.ALL)} granaries."

    st.markdown(
        f'<div class="sb-role-box"><div class="sb-role-title">{role_title}</div><div class="sb-role-desc">{role_desc}</div>'
        '<div class="sb-role-footer">MALAYSIA / PADDY SYSTEMS</div></div>',
        unsafe_allow_html=True,
    )

st.session_state["workspace_role"] = ROLE_VAL if mode == "Model Validator & Data Steward" else ROLE_KPKM


def _short_winner(label: str, max_len: int = 20) -> str:
    """Keep top KPI card subtitles concise so all cards stay uniform."""
    s = str(label or "n/a")
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def _render_automl_score_strip(D, step=None):
    """Run AutoML automatically from Step 1 and display balanced 0–100% stage scorecards.

    The full four-metric scorecard is shown on Task 1 (Check Data Quality); Tasks 2-4 show one compact
    summary line instead, so each task's own content starts near the top of the page."""
    ds = D.DATA_DIR / "transfer_stage_dataset.csv"
    dy = D.DATA_DIR / "transfer_yield_dataset.csv"
    mtime = (ds if ds.exists() else dy).stat().st_mtime if (ds.exists() or dy.exists()) else 0.0
    auto = run_full_automl_for_granary(st.session_state["granary"], str(D.DATA_DIR), mtime, allow_stale=True)

    st.session_state["tl_bundle"] = auto["bundle"]
    st.session_state["tl_assessment"] = auto["assessment"]
    st.session_state["tl_eval_results"] = auto["eval_results"]
    st.session_state["tl_choice"] = auto["choice"]
    st.session_state["tl_all_donor_ranking"] = auto["donor_table"]
    st.session_state["automl_summary"] = auto

    tab_transfer.render_refresh_controls(st.session_state["granary"])
    if auto.get("stale_code"):
        st.info("Some model results below were computed by an earlier version of the code (the precomputed cache "
                "predates a code change). They are shown for continuity; press 'Refresh' to recompute them with the "
                "current code before relying on any figure.")
    if auto.get("data_fixes"):
        st.warning(
            f"Data check: {auto['data_fixes']} out-of-range vegetation value(s) in the stage table were treated as missing before modelling."
        )
    sc = auto["scores"]
    gate_ok = bool(auto["choice"]["safeguard"]["gate_passed"])

    if step not in (None, 1):
        # Tasks 2-4: one compact line with the same live values, pointing back to Task 1 for the detail
        st.markdown(
            f"**Quality & Forecast Readiness — {st.session_state['granary']}:** "
            f"Data coverage {sc['step1_data']:.1f}% · region similarity {sc['step2_domain']:.1f}% · "
            f"forecast skill {sc['step3_automl']:.1f}% · safety gate "
            f"{'PASS' if gate_ok else 'not passed (using own history only)'} "
            f"(readiness {sc['step4_gate']:.1f}%). Full scorecard and refresh controls: Task 1 · Check Data Quality."
        )
        st.divider()
        return auto

    st.markdown(f"#### Quality & Forecast Readiness Scorecard — {st.session_state['granary']}")
    st.caption("In plain words: how complete this granary's data is, how comparable the other granaries are, how well the "
               "forecast methods performed on past seasons, and whether the automated safety checks passed. "
               "What each check means is explained under the cards; the full tables are in the expander below.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "1. Data Coverage Score",
        f"{sc['step1_data']:.1f}%",
        "Cloud-free optical + yield",
        help="Combined satellite clarity and historical yield completeness. In plain words: how much usable "
             "information exists for this granary.",
    )
    c2.metric(
        "2. Region Similarity",
        f"{sc['step2_domain']:.1f}%",
        "Best donor: " + _short_winner(sc["donor_winner"][0]),
        help=f"How comparable the other granaries are to this one; the best donor pool is {sc['donor_winner'][0]}. "
             "In plain words: which other granary's data is closest to this one's pattern.",
    )
    c3.metric(
        "3. Forecast Skill Score",
        f"{sc['step3_automl']:.1f}%",
        "Best method on past seasons",
        help=f"Top-scoring model architecture: {sc['model_winner'][0]}. In plain words: how accurately the forecast "
             "methods predicted past seasons they had not seen. The method name is a technical detail — see the "
             "expander below for what was compared.",
    )
    c4.metric(
        "4. Safety Gate Status",
        "PASS" if gate_ok else "Own history only",
        f"Readiness: {sc['step4_gate']:.1f}%",
        help="PASS = the transfer model's error was lower than the local baseline's on the same past seasons, so it is "
             "a candidate for Validator approval. Own history only = transfer is not used; the local baseline is served to "
             "prevent negative transfer (making the forecast worse).",
    )

    with st.expander("View Detailed Model & Donor Competition Breakdown (0–100%)", expanded=False):
        w1, w2, w3, w4 = st.columns(4)
        w1.info(f"**Best Donor Pool ({sc['donor_winner'][1]}%)**\n\n{sc['donor_winner'][0]}")
        w2.info(f"**Best Model ({sc['model_winner'][1]}%)**\n\n{sc['model_winner'][0]}")
        w3.info(f"**Best Feature Set ({sc['feature_winner'][1]}%)**\n\n{sc['feature_winner'][0]}")
        w4.info(f"**Best Scaling ({sc['scaling_winner'][1]}%)**\n\n{sc['scaling_winner'][0]}")

        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Comparable Region Similarity Ranking (%)**")
            st.dataframe(auto["donor_table"], hide_index=True, width="stretch")
        with t2:
            st.markdown("**Forecast Model Leaderboard (%)**")
            st.dataframe(auto["model_table"], hide_index=True, width="stretch")
    st.divider()
    return auto


def _render_validator_landing(D):
    """Start Here: what this workspace is for, how it connects to the National Overview, the four tasks with
    their real current states, and where to begin. All states come from the live freshness, AutoML and
    governance data — nothing is hardcoded."""
    from acts_transfer import governance as gov
    from acts_transfer.freshness_loop import check_data_freshness
    from dashboard.tab_overview import _load_automl_raw

    explain.page_header(
        "Model Validation Overview",
        "Use this workspace to check the quality of paddy data, review whether information from different granaries "
        "is suitable for model development, and examine model validation evidence.")
    st.markdown(
        "**How this workspace fits CTS:** the National Overview shows *what is happening* across the granaries; this "
        "workspace checks *whether the data and model results behind it can be trusted*. Validation decisions recorded "
        "here determine which granaries the Overview shows as having a verified forecast."
    )
    st.caption("National Overview — understand paddy yield conditions  →  Model Validator — check data quality and model "
               "evidence  →  Validation decision — record what has been checked  →  National Overview — reflects only the verified status.")

    # the four tasks, with their live states
    fresh = check_data_freshness(getattr(D, "yh", pd.DataFrame()))
    data_status = ("Attention required" if fresh.get("is_stale") else "Completed")
    data_note = (f"Harvest records run through {fresh['max_data_year']} ({fresh['lag_years']} year behind the system date)."
                 if fresh.get("is_stale") else "Harvest records are up to date.")
    automl = _load_automl_raw()
    rows = automl.get("summary", []) if isinstance(automl, dict) else []
    verdicts = [str(r.get("Verdict", "")) for r in rows if isinstance(r, dict)]
    n_pass = sum(1 for v in verdicts if v.upper() == "PASS")
    perf_status = "Results available" if n_pass else "Not started"
    perf_note = (f"Safety-gate results exist for {n_pass} of {len(D.ALL)} granaries." if n_pass
                 else "No model evaluation results are on file yet.")
    reg = gov.load()
    n_app, _n_loc, n_pend = gov.counts(D.ALL, reg)
    decision_status = f"{n_app} approved · {n_pend} pending" if (n_app or n_pend) else "Not started"
    decision_note = f"{n_app} granary has a Validator-approved forecast; {n_pend} await a decision." if n_app else "No validation decision recorded yet."

    tasks = [
        ("1 · Check Data Quality", "Are the available data complete, recent and usable?", data_status, data_note),
        ("2 · Check Granary Suitability", "Is information from another granary suitable for model development?", "Assessed per granary", "Open Task 2 (Check Granary Suitability) to review the current donor-screening results for the selected granary."),
        ("3 · Review Model Performance", "How well did the models predict past yields?", perf_status, perf_note),
        ("4 · Review Validation & Sign-Off", "Has the evidence been reviewed and a decision recorded?", decision_status, decision_note),
    ]
    cols = st.columns(2, gap="medium")
    for i, (title, meaning, status, note) in enumerate(tasks):
        with cols[i % 2].container(border=True):
            st.markdown(f"**{title}** — {meaning}")
            st.caption(f"Status: **{status}**. {note}")
    # VAL-3: the actual granaries awaiting a validation decision, from the live governance registry
    reg = gov.load()
    pend_names = [g for g in D.ALL if gov.effective(g, reg)["status"] == gov.PENDING]
    if pend_names:
        who = ", ".join(pend_names[:9])
        st.caption(f"Granaries awaiting a validation decision: **{who}.** Open one in the granary selector, "
                   "then go to Task 4 to review its evidence and record the decision.")
    st.info("**Where to start:** Task 1 (Check Data Quality) — the data checks come first, because every later "
            " judgement depends on them. Use the steps in the sidebar, or the Next buttons on each page.")
    st.caption("Passing a check never automatically means a model is approved. Approval is recorded only in Task 4, "
               "under the existing governance rules.")


def _go(step=None, mode_=None):
    if step is not None:
        st.session_state["validator_step"] = step
    if mode_ is not None:
        st.session_state["nav_mode"] = mode_
    st.session_state["scroll_top"] = True
    st.rerun()


# ----------------------------------------------------------------------
# Route views
# ----------------------------------------------------------------------
def _app():
    if mode == OVERVIEW_MODE:
        tab_overview.render_overview_hub(D)

    elif mode == "KPKM Programme Manager":
        page_idx = st.session_state["kpkm_page_idx"]
        if page_idx == -1:
            portfolio.render_overview(D)
        elif page_idx == 0:
            tab_map.render_leaflet_map(D, role="kpkm")                      # draws its own granary banner
        else:
            portfolio.render_granary_banner(D, "Reference year applies to the overview and map; this page covers all seasons" if page_idx in (1, 2) else None)
            if page_idx == 1:
                tab_yield.render_yield_view("historical", D)
            elif page_idx == 2:
                tab_yield.render_yield_view("outlook", D)
            else:
                tab_advisory.render_decision_brief(D)

    else:
        # Locked CSV ingestion & continuous retraining panel (set allow_upload=True to unlock)
        tab_transfer.render_steward_ingestion_panel(D, allow_upload=False)

        step = st.session_state["validator_step"]
        if step == 0:
            _render_validator_landing(D)
        elif step == 5:
            tab_reliability.render_health(D)
        else:
            if step in STEP_TITLES:
                st.markdown(f"## {STEP_TITLES[step]}")

            _render_automl_score_strip(D, step=step)

            if step == 1:
                tab_map.render_leaflet_map(D, role="validator", title="Step 1 · Check Satellite & Harvest Data Coverage")
                st.divider()
                if st.button("Next: check whether other granaries are suitable →", key="nx_1", width="stretch"):
                    _go(2)
            elif step == 2:
                tab_transfer.render_domain_audit(D)
                st.divider()
                c1, c2 = st.columns([1, 2])
                if c1.button("← Back: check data quality", key="bk_2", width="stretch"):
                    _go(1)
                if c2.button("Next: review how well the models performed →", key="nx_2", width="stretch"):
                    _go(3)
            elif step == 3:
                tab_transfer.render_benchmark_audit(D)
                st.divider()
                c1, c2 = st.columns([1, 2])
                if c1.button("← Back: granary suitability", key="bk_3", width="stretch"):
                    _go(2)
                if c2.button("Next: review the evidence and record a decision →", key="nx_3", width="stretch"):
                    _go(4)
            else:
                tab_transfer.render_validator_signoff(D)
                st.divider()
                c1, c2 = st.columns([1, 2])
                if c1.button("← Back: model performance", key="bk_4", width="stretch"):
                    _go(3)
                if c2.button("Finish & Return to National Overview →", key="nx_4", width="stretch"):
                    _go(mode_=OVERVIEW_MODE)


# The login-first guard ran at the top (require_login), so by this point the user is either
# authenticated or login is disabled — the dashboard renders directly, exactly once.
_app()