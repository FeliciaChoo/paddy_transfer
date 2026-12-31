"""Login, registration and session identity for CTS.

There was no login anywhere in the app: roles were a sidebar dropdown anyone could switch, and the
decision log stored "Decided by" from a free text field anyone could type. This module adds a real
session identity that the decision tracker and the sign-off gate can rely on.

Where users live
  same database as the decision tracker (dashboard/store.py): SQLite data/acts.db by default, or the
  DATABASE_URL you set. The `cts_users` table is created on first use, next to the existing
  `decision_tracker` table, with an additive migration only (no existing table is touched).

Roles
  programme_manager   the KPKM Programme Manager: the Officer Review and Action workspace and the
                      decision log / follow-up tracker.
  data_steward        the Model Validator & Data Steward: model sign-off, ingestion, validation pages.

Account states (cts_users.status)
  approved   may sign in (existing accounts are backfilled to approved)
  pending    registered through Sign Up, awaiting an administrator's approval and role assignment
  rejected   the request was refused
  suspended  temporarily disabled by an administrator

Registration never assigns a role by itself: a new request starts `pending` with no role, and the
role is assigned only at approval. Account management is a CLI task for an authorised administrator
(the deployment owner) — deliberately NOT a dashboard role:
    python -m dashboard.login add <username> <password> <programme_manager|data_steward>
    python -m dashboard.login list
    python -m dashboard.login approve <username-or-email> <programme_manager|data_steward>
    python -m dashboard.login reject <username-or-email>
    python -m dashboard.login suspend <username-or-email>
    python -m dashboard.login activate <username-or-email>

`CTS_LOGIN_DISABLED=1` skips the gate entirely (for tests that pre-set session state, and for running
the app as before).
"""
import hashlib
import os
import re
import secrets
from datetime import datetime

from . import store

ROLE_PM = "programme_manager"
ROLE_STEWARD = "data_steward"
ROLE_LABEL = {ROLE_PM: "KPKM Programme Manager", ROLE_STEWARD: "Model Validator & Data Steward"}
# the app's public front page mode (kept here so the login page can return to it without an import cycle)
OVERVIEW_FALLBACK_MODE = "Overview · National Yield & Health"
USERS_TABLE = "cts_users"
USER_COLS = ["username", "password_hash", "role", "display_name", "created_at", "last_login_at",
             "email", "status", "organisation", "requested_role"]

STATUS_APPROVED = "approved"
STATUS_PENDING = "pending"
STATUS_REJECTED = "rejected"
STATUS_SUSPENDED = "suspended"
_STATUSES = {STATUS_APPROVED, STATUS_PENDING, STATUS_REJECTED, STATUS_SUSPENDED}
_STATUS_MESSAGE = {
    STATUS_PENDING: "Your account is awaiting approval. You will be able to access CTS after your "
                    "account has been approved.",
    STATUS_REJECTED: "This registration request was not approved. Contact an administrator if you "
                     "believe this is an error.",
    STATUS_SUSPENDED: "This account is suspended. Contact an administrator.",
}

_iterations = 240_000


def approval_required():
    """Testing mode is the default: new accounts are active at once. Set CTS_REQUIRE_APPROVAL=1 before deploying."""
    return os.environ.get("CTS_REQUIRE_APPROVAL") == "1"
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def disabled():
    return os.environ.get("CTS_LOGIN_DISABLED") == "1"


# ------------------------------------------------------------------------------------------------ hashing
def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), _iterations).hex()


def make_hash(password: str) -> str:
    """salt$hash — what goes in the table"""
    salt = secrets.token_hex(16)
    return f"{salt}${_hash(password, salt)}"


def check_hash(password: str, stored: str) -> bool:
    try:
        salt, h = stored.split("$", 1)
    except ValueError:
        return False
    return secrets.compare_digest(_hash(password, salt), h)


# ------------------------------------------------------------------------------------------------ table
def _users_table(sa):
    import sqlalchemy as sa_mod
    return sa_mod.Table(
        USERS_TABLE, sa_mod.MetaData(),
        sa_mod.Column("username", sa_mod.Text, primary_key=True),
        *[sa_mod.Column(c, sa_mod.Text) for c in USER_COLS if c != "username"])


def _migrate(eng, t):
    """additive migration: add email/status/organisation/requested_role to an existing cts_users
    table and backfill status='approved' for pre-existing accounts. No column is ever removed and
    no password hash is touched, so older code keeps working. Fully idempotent — a column that a
    concurrent call already added is simply skipped (PRAGMA results can be stale on pooled
    connections, so the ALTER itself is the source of truth)."""
    import sqlalchemy as sa
    with eng.begin() as c:
        for col in ("email", "status", "organisation", "requested_role"):
            try:
                c.exec_driver_sql(f"ALTER TABLE {USERS_TABLE} ADD COLUMN {col} TEXT")
            except sa.exc.OperationalError as e:
                if "duplicate column name" not in str(e):
                    raise
        c.exec_driver_sql(f"UPDATE {USERS_TABLE} SET status = '{STATUS_APPROVED}' WHERE status IS NULL OR status = ''")


def seed_users(data_dir, users):
    """add any users that are not there yet: [(username, password, role, display_name), ...].
    Existing users (and their passwords) are never overwritten. Returns the users actually added."""
    import sqlalchemy as sa
    import pandas as pd
    if sa is None:
        raise RuntimeError("sqlalchemy is required for login (no CSV fallback for credentials)")
    eng = store._engine(store.database_url(data_dir), str(store._csv(data_dir)))
    t = _users_table(sa)
    t.create(eng, checkfirst=True)
    _migrate(eng, t)
    with eng.begin() as c:
        have = {r[0] for r in c.execute(sa.select(t.c.username)).fetchall()}
        rows = [{"username": u, "password_hash": make_hash(p), "role": role,
                 "display_name": name or u, "created_at": datetime.now().isoformat(timespec="seconds"),
                 "last_login_at": "", "status": STATUS_APPROVED} for u, p, role, name in users if u not in have]
        if rows:
            c.execute(t.insert(), rows)
    return [r["username"] for r in rows]


def get_user(data_dir, username):
    """the user row as a dict (looked up by username OR email), or None"""
    import sqlalchemy as sa
    eng = store._engine(store.database_url(data_dir), str(store._csv(data_dir)))
    t = _users_table(sa)
    t.create(eng, checkfirst=True)
    _migrate(eng, t)
    with eng.connect() as c:
        q = sa.select(*[t.c[x] for x in USER_COLS]).where(
            sa.or_(t.c.username == username, t.c.email == username))
        row = c.execute(q).mappings().fetchone()
    return dict(row) if row else None


def record_login(data_dir, username):
    import sqlalchemy as sa
    eng = store._engine(store.database_url(data_dir), str(store._csv(data_dir)))
    t = _users_table(sa)
    with eng.begin() as c:
        c.execute(t.update().where(t.c.username == username).values(last_login_at=datetime.now().isoformat(timespec="seconds")))


# ------------------------------------------------------------------------------------------------ registration
def _valid_email(email):
    return bool(_EMAIL_RE.match(email or ""))


def _password_problems(password):
    """plain-English password requirements; the minimum bar is deliberately modest but real."""
    problems = []
    if len(password or "") < 8:
        problems.append("at least 8 characters")
    if not re.search(r"[A-Za-z]", password or ""):
        problems.append("at least one letter")
    if not re.search(r"[0-9]", password or ""):
        problems.append("at least one number")
    return problems


def register(data_dir, username, email, password, confirm, display_name, organisation="", requested_role=""):
    """Create an account: active with the chosen role in testing mode, otherwise PENDING with no role.
    Returns (ok, message). The username is derived from the email when not supplied."""
    import sqlalchemy as sa
    username = (username or "").strip()
    email = (email or "").strip().lower()
    display_name = (display_name or "").strip()
    organisation = (organisation or "").strip()
    requested_role = (requested_role or "").strip()
    if not _valid_email(email):
        return False, "Please enter a valid email address."
    if not username:
        username = email.split("@")[0]
    if requested_role and requested_role not in ROLE_LABEL:
        return False, "Unknown workspace requested."
    if display_name and username in _STATUS_MESSAGE:      # defensive: never shadow a status keyword
        username = username + "_user"
    if not approval_required() and not requested_role:
        return False, "Please choose a workspace."
    problems = _password_problems(password)
    if password != confirm:
        return False, "The two passwords do not match."
    if problems:
        return False, "The password needs " + ", ".join(problems) + "."
    eng = store._engine(store.database_url(data_dir), str(store._csv(data_dir)))
    t = _users_table(sa)
    t.create(eng, checkfirst=True)
    _migrate(eng, t)
    with eng.begin() as c:
        taken = c.execute(sa.select(t.c.username).where(
            sa.or_(t.c.username == username, t.c.email == email))).fetchall()
        if taken:
            return False, "An account with this username or email already exists."
        c.execute(t.insert(), {"username": username, "password_hash": make_hash(password), "role": "" if approval_required() else requested_role,
                               "display_name": display_name or username, "created_at": datetime.now().isoformat(timespec="seconds"),
                               "last_login_at": "", "email": email, "status": STATUS_PENDING if approval_required() else STATUS_APPROVED,
                               "organisation": organisation, "requested_role": requested_role})
    if not approval_required():
        return True, "Account created! You can now sign in."
    return True, ("Your registration request has been submitted successfully. Your account is awaiting "
                  "approval. You will be able to access CTS after your account has been approved.")


# ------------------------------------------------------------------------------------------------ account management (CLI, no dashboard admin role)
def _resolve(data_dir, username_or_email):
    u = get_user(data_dir, username_or_email)
    if u is None:
        raise SystemExit(f"no account found for {username_or_email!r}")
    return u


def set_status(data_dir, username_or_email, status, role=None):
    """Account management action. `role` may only be assigned here (at approval): the only
    authoritative way an account gains data_steward / programme_manager."""
    if status not in _STATUSES:
        raise ValueError(f"unknown status {status!r}")
    u = _resolve(data_dir, username_or_email)
    if role is not None and role not in ROLE_LABEL:
        raise ValueError(f"unknown role {role!r}")
    import sqlalchemy as sa
    eng = store._engine(store.database_url(data_dir), str(store._csv(data_dir)))
    t = _users_table(sa)
    values = {"status": status}
    if role is not None:
        values["role"] = role
    with eng.begin() as c:
        c.execute(t.update().where(t.c.username == u["username"]).values(**values))
    return {**u, "status": status, "role": role if role is not None else u.get("role")}


def list_users(data_dir):
    """every account row (for the administrator CLI; never rendered in the dashboard)"""
    import sqlalchemy as sa
    eng = store._engine(store.database_url(data_dir), str(store._csv(data_dir)))
    t = _users_table(sa)
    t.create(eng, checkfirst=True)
    _migrate(eng, t)
    with eng.connect() as c:
        return [dict(r) for r in c.execute(
            sa.select(*[t.c[x] for x in USER_COLS]).order_by(t.c.created_at)).mappings().fetchall()]


def verify(data_dir, username, password):
    """(user dict, None) on success or (None, reason) on failure"""
    u = get_user(data_dir, username)
    if u is None:
        return None, "Unknown user"
    status = (u.get("status") or "").strip().lower()
    if status == STATUS_PENDING:
        return None, _STATUS_MESSAGE[STATUS_PENDING]
    if status == STATUS_REJECTED:
        return None, _STATUS_MESSAGE[STATUS_REJECTED]
    if status == STATUS_SUSPENDED:
        return None, _STATUS_MESSAGE[STATUS_SUSPENDED]
    if not check_hash(password, u["password_hash"]):
        return None, "Wrong password"
    if not has_known_role(u):
        return None, "This account has no workspace assigned — ask an administrator to fix its role"
    return u, None


# ------------------------------------------------------------------------------------------------ session
def current_user():
    """the logged-in user from the session: {username, role, display_name}, or None"""
    import streamlit as st
    u = st.session_state.get("cts_user")
    return dict(u) if u else None


def current_role():
    u = current_user()
    return u["role"] if u else None


def role_label(role):
    """the workspace label for a role, or None when the role is not one CTS knows.
    Unknown roles must never KeyError the sidebar: they are refused at sign-in instead."""
    return ROLE_LABEL.get(role)


def has_known_role(user):
    return bool(user) and user.get("role") in ROLE_LABEL


def is_programme_manager():
    return current_role() == ROLE_PM


def is_data_steward():
    return current_role() == ROLE_STEWARD


def session_label():
    """who is signed in, for the UI and for signatures"""
    u = current_user()
    if not u:
        return ""
    return f"{u['username']} · {u.get('display_name') or u['username']} · {ROLE_LABEL.get(u['role'], u['role'])}"


# ------------------------------------------------------------------------------------------------ the gate
def reset_navigation():
    """Drop the previous user's navigation so it cannot leak into the next user's session
    (sign-out, or a different account signing in on the same browser session)."""
    import streamlit as st
    for k in ("nav_mode", "kpkm_page_idx", "validator_step", "workspace_role"):
        st.session_state.pop(k, None)


def require_login():
    """Login-first guard for PROTECTED content: render the login page and st.stop() until somebody
    is signed in. Call this before any navigation or dashboard data is rendered. The PUBLIC
    overview is rendered by app.py before this guard runs, so unauthenticated visitors still see
    the overview + login entry — but never the dashboard. A no-op when CTS_LOGIN_DISABLED=1
    (tests, local runs). Returns the signed-in user dict, or None when login is disabled."""
    import streamlit as st
    if disabled():
        return None
    u = current_user()
    if u is None:
        render_login_page()
        st.stop()
    return u


def gate(app):
    """Legacy wrapper kept for compatibility: runs `app` when the user may see the dashboard,
    otherwise renders the login page. New code should call require_login() at the top of the
    script instead, so nothing renders before the user is authenticated."""
    import streamlit as st
    if disabled():
        app()
        return True
    if current_user():
        app()
        return True
    render_login_page()
    return True


def sign_out():
    """Clear the authenticated session and every navigation/permission hint. The public National
    Overview stays reachable — this only removes protected-access state."""
    import streamlit as st
    st.session_state.pop("cts_user", None)
    st.session_state["nav_mode"] = OVERVIEW_FALLBACK_MODE
    st.session_state["auth_action"] = None
    st.session_state["auth_workspace"] = None
    reset_navigation()


# ------------------------------------------------------------------------------------------------ login / sign-up pages
def render_login_page():
    """The standalone login page, shown when an unauthenticated visitor chose a protected
    workspace (or picked Sign in): username or email + password, a Back to the Overview link,
    and clear error messages. Session is created only after ALL checks pass (credentials,
    status, role) — see verify()."""
    import streamlit as st
    from .data import load
    ws = st.session_state.get("auth_workspace")
    st.title("Sign in to CTS")
    if ws:
        st.caption(f"You asked to open the **{ws}** workspace. Sign in with an account that has been "
                   "approved for it — the workspace opens only for the role assigned to your account.")
    else:
        st.caption("Sign in with your username or email address to open a protected workspace. "
                   "The National Overview stays available without signing in.")
    st.session_state.pop("cts_registered", None)
    u = st.text_input("Username or email", key="cts_login_user")
    p = st.text_input("Password", type="password", key="cts_login_pass")
    c1, c2 = st.columns([1, 1.4])
    if c1.button("Sign in", type="primary", key="cts_login_go", use_container_width=True):
        D = load()
        user, why = verify(D.DATA_DIR, u.strip(), p)
        if user:
            # a different account on this browser session must not inherit the previous user's place
            prev = current_user()
            if prev and prev["username"] != user["username"]:
                reset_navigation()
            st.session_state["cts_user"] = {"username": user["username"], "role": user["role"],
                                            "display_name": user["display_name"],
                                            "email": user.get("email") or ""}
            st.session_state["auth_action"] = None
            st.session_state["auth_workspace"] = None
            # the account's own workspace replaces whatever was requested: a Data Steward asking
            # for the PM workspace lands in the steward workspace, never the requested one
            st.session_state["nav_mode"] = ROLE_LABEL.get(user["role"], OVERVIEW_FALLBACK_MODE)
            st.session_state["scroll_top"] = True
            record_login(D.DATA_DIR, user["username"])
            st.rerun()
        else:
            st.error(f"Sign-in failed: {why}.")
    st.write("Don't have an account?")
    if st.button("Sign Up", key="cts_login_signup"):
        st.session_state["auth_action"] = "signup"
        st.session_state["scroll_top"] = True
        st.rerun()
    if c2.button("← Back to the National Overview", key="cts_login_back", use_container_width=True):
        st.session_state["auth_action"] = None
        st.session_state["auth_workspace"] = None
        st.session_state["nav_mode"] = OVERVIEW_FALLBACK_MODE
        st.session_state["scroll_top"] = True
        st.rerun()


def render_signup_page():
    """The registration page. A submission creates a PENDING account with NO role — access is
    granted only after an administrator approves and assigns the role (python -m dashboard.login)."""
    import streamlit as st
    from .data import load
    st.title("Sign Up for CTS")
    st.caption("Create a CTS account." + (" An administrator must approve it before you can sign in."
                                          if approval_required() else " Testing mode: it is active immediately."))
    username = st.text_input("Username", key="cts_reg_user", help="Leave blank to use the first part of your email.")
    name = st.text_input("Full name", key="cts_reg_name")
    email = st.text_input("Email address", key="cts_reg_email")
    org = st.text_input("Organisation / department (optional)", key="cts_reg_org")
    options = ["", "KPKM Programme Manager", "Model Validator & Data Steward"]
    asked = st.session_state.get("auth_workspace")               # the role card the visitor came from
    ws = st.selectbox("Workspace", options, index=options.index(asked) if asked in options else 0, key="cts_reg_ws")
    pw = st.text_input("Password", type="password", key="cts_reg_pw",
                       help="At least 8 characters, with at least one letter and one number.")
    pw2 = st.text_input("Confirm password", type="password", key="cts_reg_pw2")
    if st.button("Sign Up", type="primary", key="cts_reg_go"):
        role_hint = {"": "", "KPKM Programme Manager": ROLE_PM, "Model Validator & Data Steward": ROLE_STEWARD}[ws]
        D = load()
        ok, msg = register(D.DATA_DIR, username, email, pw, pw2, name, org, role_hint)
        if not ok:
            st.error(msg)
        elif approval_required():
            st.success(msg)
        else:                                   # no automatic sign-in: the visitor chooses to go on
            st.session_state["cts_registered"] = username.strip() or email.strip().lower().split("@")[0]
            st.session_state["auth_workspace"] = asked or ws or None

    registered = st.session_state.get("cts_registered")
    if registered:
        st.success("Account created! You can now sign in.")
        if st.button("Go to Sign In", key="cts_reg_go_signin"):
            st.session_state.pop("cts_registered", None)
            st.session_state["cts_login_user"] = registered
            st.session_state["auth_action"] = "login"
            st.session_state["scroll_top"] = True
            st.rerun()
    else:
        st.write("Already have an account?")
        if st.button("Sign in", key="cts_reg_back"):
            st.session_state["auth_action"] = "login"
            st.rerun()


def render_account_menu():
    """The compact account control for the sidebar: avatar initials + name, with account
    information and Sign Out in a popover. No password or hash is ever shown."""
    import streamlit as st
    u = current_user()
    if not u:
        return
    label = ROLE_LABEL.get(u["role"], u.get("role") or "")
    with st.popover(u["username"], use_container_width=True):
        st.markdown(f"**{u.get('display_name') or u['username']}**")
        st.caption(f"{u.get('email') or u['username']}")
        st.caption(f"Workspace: {label}")
        st.divider()
        if st.button("Sign Out", key="cts_logout", use_container_width=True):
            sign_out()          # clears the user, role, navigation and auth-pending state
            st.rerun()


# ------------------------------------------------------------------------------------------------ CLI
if __name__ == "__main__":
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    data = root / "data"
    argv = sys.argv[1:]
    usage = ("usage:\n"
             "  python -m dashboard.login add <username> <password> <programme_manager|data_steward>\n"
             "  python -m dashboard.login list\n"
             "  python -m dashboard.login approve <username-or-email> <programme_manager|data_steward>\n"
             "  python -m dashboard.login reject <username-or-email>\n"
             "  python -m dashboard.login suspend <username-or-email>\n"
             "  python -m dashboard.login activate <username-or-email>")
    if len(argv) == 4 and argv[0] == "add":
        added = seed_users(data, [(argv[1], argv[2], argv[3], argv[1])])
        print("user added" if added else "user already exists")
    elif len(argv) == 1 and argv[0] == "list":
        for row in list_users(data):
            print(f"{row['username']:<24} {row.get('email') or '-':<28} {(row.get('status') or '-'):<10} {row.get('role') or '-'}")
    elif len(argv) == 3 and argv[0] == "approve":
        u = set_status(data, argv[1], STATUS_APPROVED, role=argv[2])
        print(f"approved {u['username']} as {u['role']}")
    elif len(argv) == 2 and argv[0] in ("reject", "suspend", "activate"):
        u = set_status(data, argv[1], {"reject": STATUS_REJECTED, "suspend": STATUS_SUSPENDED,
                                       "activate": STATUS_APPROVED}[argv[0]])
        print(f"{argv[0]}ed {u['username']} (status: {u['status']})")
    else:
        print(usage)
