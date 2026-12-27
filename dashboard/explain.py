"""Shared explanation layer for the Programme Manager workspace.

Every major chart, indicator and recommendation answers four questions, in plain language:
    WHAT it is   ·   WHY it matters   ·   SO WHAT it suggests   ·   WHAT NEXT to consider

It also holds the status vocabulary, so colour is ALWAYS paired with an icon and a text label:
    green  ✓ Routine monitoring      amber  ! Priority review
    grey   i Data to verify   red    ✗ Critical  (reserved: no current CTS rule supports a critical class)

Nothing here computes analytical results; it only presents them.
"""
import html

import streamlit as st

# ---------------------------------------------------------------------------------------------------- status vocabulary
STATUS = {
    "ok":       dict(label="Routine monitoring",       icon="✓", bg="#E6F4EA", fg="#14532D", border="#15803D", map="#15803D"),
    "review":   dict(label="Priority review",         icon="!", bg="#FEF3C7", fg="#78350F", border="#D97706", map="#D97706"),
    "critical": dict(label="Critical",                icon="✗", bg="#FEE2E2", fg="#7F1D1D", border="#B91C1C", map="#B91C1C"),
    "nodata":   dict(label="Data to verify", icon="i", bg="#E5E7EB", fg="#1F2937", border="#6B7280", map="#6B7280"),
}


def badge(kind, text=None):
    """A colour + text pill (the pill's background/border colour carries the status; no symbol character —
    the wording and colour together distinguish the statuses)."""
    s = STATUS[kind]
    return (f'<span class="acts-badge" style="background:{s["bg"]};color:{s["fg"]};border:1px solid {s["border"]};">'
            f'{html.escape(text or s["label"])}</span>')


# ---------------------------------------------------------------------------------------------------- plain-language glossary
GLOSSARY = {
    "NDVI": "Vegetation greenness measured from satellite images (0 = bare, closer to 1 = dense green). It rises as the crop grows. "
            "It shows how green the crop looks, not why.",
    "Clear-sky coverage": "Share of the 10-day satellite windows in the year that were free of heavy cloud. Low coverage means the satellite "
                          "could not see the fields well, so greenness readings for that year are less reliable.",
    "SD": "Standard deviation: a yardstick for 'how unusual'. -1 SD means a value about one typical year-to-year swing below the granary's own average.",
    "MAE": "Average miss: on average, how many kg/ha the forecast was away from the reported yield. Same unit as yield; smaller is better.",
    "RMSE": "Typical miss, with big misses counting extra. Same unit as yield; smaller is better. Always at least as large as MAE.",
    "Baseline": "A simple reference forecast (for example 'same as last year' or the long-run trend). A complex model is only worth using if it beats these.",
    "Replay": "A back-test: for each past year the forecast is made using ONLY earlier years, then compared with what was actually reported.",
    "Delta_NT": "How much the transfer model's prediction error (RMSE) differs from the best local baseline's error, "
                "measured on the same past seasons. Negative = the transfer model's error was lower in this evaluation; "
                "zero = equal; positive = higher. It is a safety check, not proof that transfer learning works in general.",
    "Donor": "A granary whose historical data is lent to the granary being assessed, to make up for its short record.",
    "Negative transfer": "When using another granary's data makes the forecast worse instead of better. CTS's safeguard "
                         "refuses to use transfer in that case and falls back to the local baseline.",
    "Sign-off": "A named Model Validator reviewed the evidence and approved (or rejected) the transfer model for this granary.",
    "Scenario": "A 'what if' year: weather and crop-greenness inputs are shifted to what a dry or wet year looked like in past data. It is an assumption, not a weather forecast.",
}


def term(name):
    """tooltip text for st.metric(help=...)"""
    return GLOSSARY.get(name, "")


# ---------------------------------------------------------------------------------------------------- CSS
def inject_css():
    st.markdown(
        """
        <style>
        .acts-badge { display:inline-block; font-size:12.5px; font-weight:700; padding:3px 10px; border-radius:999px; white-space:nowrap; }
        .cts-status-pill { display:inline-block; font-size:12px; font-weight:700; padding:2px 9px; border-radius:999px; white-space:nowrap; }
        .cts-status-legend { display:inline-block; font-size:12px; font-weight:700; padding:2px 10px; border-radius:999px; margin-right:2px; }
        .acts-chip  { display:inline-block; font-size:12px; padding:2px 9px; margin:2px 4px 2px 0; border-radius:8px; background:#EEF2EA; color:#0B2117; border:1px solid #C8D4BC; }
        .acts-hero  { background:#FFFFFF; border:1px solid #C8D4BC; border-left:6px solid #769D18; border-radius:14px; padding:16px 20px; margin:6px 0 14px 0; }
        .acts-hero h2 { margin:0 0 4px 0 !important; padding:0 !important; }
        .acts-hero p  { margin:0; color:#43544B; font-size:15px; line-height:1.5; }
        .acts-hero .acts-sub { margin-top:6px; font-size:13px; color:#43544B; }
        .acts-where { background:#0B2117; color:#F7F8F3; border-radius:12px; padding:10px 16px; margin:0 0 10px 0; font-size:14px; }
        .acts-where b { color:#D9F99D; }
        .acts-wwsn  { background:#FFFFFF; border:1px solid #C8D4BC; border-radius:12px; padding:12px 16px; margin:6px 0 12px 0; }
        .acts-wwsn .row { display:grid; grid-template-columns:128px 1fr; gap:10px; padding:5px 0; border-bottom:1px dashed #E2E8DC; font-size:14px; line-height:1.45; }
        .acts-wwsn .row:last-child { border-bottom:none; }
        .acts-wwsn .k { font-weight:700; color:#3F5B1B; text-transform:uppercase; font-size:11.5px; letter-spacing:.05em; padding-top:2px; }
        .acts-note  { background:#F3F6EE; border:1px solid #D5DFC8; border-radius:10px; padding:10px 14px; font-size:13.5px; color:#2B3A31; margin:6px 0 10px 0; }
        .acts-warn  { background:#FFFBEB; border:1px solid #F3D28B; border-left:5px solid #D97706; border-radius:10px; padding:10px 14px; font-size:14px; color:#4A2B05; margin:6px 0 12px 0; }
        .acts-sim   { background:#F1F5F9; border:1px dashed #64748B; border-radius:10px; padding:10px 14px; font-size:14px; color:#1E293B; margin:6px 0 10px 0; }
        .acts-legend span.sw { display:inline-block; min-width:22px; text-align:center; border-radius:6px; padding:1px 6px; margin-right:6px; font-weight:700; }
        [data-testid="stBaseButton-primary"] { background-color:#DCEFC2 !important; border-color:#9DB387 !important; color:#0B2117 !important; font-weight:700; }
        [data-testid="stBaseButton-primary"]:hover { background-color:#C9E49A !important; border-color:#769D18 !important; color:#0B2117 !important; }
        [data-testid="stBaseButton-secondary"] { border-color:#9DB387 !important; color:#0B2117 !important; }
        [data-testid="stBaseButton-secondary"]:hover { border-color:#769D18 !important; color:#3F5B1B !important; }
        @media (max-width: 720px) { .acts-wwsn .row { grid-template-columns:1fr; gap:2px; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------------------------------- building blocks
def page_header(title, purpose, who_for=None):
    """Page title + one-sentence purpose. Plain text only."""
    extra = f'<div class="acts-sub">{html.escape(who_for)}</div>' if who_for else ""
    st.markdown(f'<div class="acts-hero"><h2>{html.escape(title)}</h2><p>{html.escape(purpose)}</p>{extra}</div>', unsafe_allow_html=True)


def wwsn(what, why, so_what, next_, title="What am I looking at?", expanded=False, card=False):
    """The consistent four-question explanation. By default it sits in a collapsed expander so pages stay uncluttered;
    pass card=True to show it open as a card (used where the explanation is the main message)."""
    rows = [("What", what), ("Why it matters", why), ("So what", so_what), ("What next", next_)]
    body = "".join(f'<div class="row"><div class="k">{k}</div><div>{html.escape(v)}</div></div>' for k, v in rows if v)
    block = f'<div class="acts-wwsn">{body}</div>'
    if card:
        st.markdown(block, unsafe_allow_html=True)
    else:
        with st.expander(f"ⓘ {title}", expanded=expanded):
            st.markdown(block, unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="acts-note">{html.escape(text)}</div>', unsafe_allow_html=True)


def warn(text):
    st.markdown(f'<div class="acts-warn">{html.escape(text)}</div>', unsafe_allow_html=True)


def simulated_notice(text="Simulated outcome, not an observation. A scenario shows what the model produces under an assumption; it is not a prediction of the weather and not a guaranteed result."):
    st.markdown(f'<div class="acts-sim"><b>Simulated.</b> {html.escape(text)}</div>', unsafe_allow_html=True)


def legend(items, title=None):
    """items: [(kind_or_hex, glyph, label)] rendered as swatch + glyph + text"""
    parts = []
    for k, glyph, label in items:
        s = STATUS.get(k)
        bg, fg = (s["bg"], s["fg"]) if s else (k, "#FFFFFF")
        parts.append(f'<span class="sw" style="background:{bg};color:{fg};border:1px solid {(s or {}).get("border", k)};">{html.escape(glyph)}</span>{html.escape(label)}')
    head = f"<b>{html.escape(title)}</b> &nbsp; " if title else ""
    st.markdown(f'<div class="acts-legend" style="font-size:13px;line-height:2.1;">{head}{" &nbsp;·&nbsp; ".join(parts)}</div>', unsafe_allow_html=True)


def chips(values):
    return "".join(f'<span class="acts-chip">{html.escape(str(v))}</span>' for v in values)


def kg(x):
    """'4,292 kg/ha' or 'not available'"""
    try:
        return "not available" if x is None or x != x else f"{x:,.0f} kg/ha"
    except TypeError:
        return "not available"


# ---------------------------------------------------------------------------------------------------- annual summary
NON_CAUSAL = "These patterns occurred together; the data does not show that one caused the others."


def annual_summary(year, z):
    """(title, text) for one year. `z` maps chart labels to distance from the 2017–2025 average in SD."""
    def place(v):
        if abs(v) < 0.3:
            return "close to usual"
        side = "above" if v > 0 else "below"
        if abs(v) < 1:
            return f"slightly {side} usual"
        return f"far {side} usual" if abs(v) >= 1.75 else f"noticeably {side} usual"

    y = z.get("Reported Yield (kg/ha)")
    if y is None:
        return f"{year}: no yield summary", "No reported yield is available for this year."
    heat = z.get("Mean Temperature")
    if y <= -1 and heat is not None and heat >= 1:
        head = "Potential heat stress"
    else:
        head = "Lower-yield year" if y <= -1 else "Higher-yield year" if y >= 1 else "Yield within its usual range"
    text = [f"National paddy yield was {place(y)} ({y:+.1f} standard deviations)."]
    for key, name in (("Mean Temperature", "Temperature"), ("Annual Rainfall", "Rainfall")):
        if key in z:
            text.append(f"{name} was {place(z[key])}.")
    veg = [z[k] for k in ("Crop Greenness (EVI)", "Crop Greenness (NDVI)") if k in z]
    if veg:
        if abs(y) >= 1 and max(map(abs, veg)) < abs(y) / 2:
            text.append("Crop greenness moved much less than yield, so greenness alone may not capture yield-related stress.")
        else:
            text.append("Crop greenness: " + ", ".join(
                f"{k.split('(')[1][:-1]} {place(z[k])}" for k in ("Crop Greenness (EVI)", "Crop Greenness (NDVI)") if k in z) + ".")
    text.append(NON_CAUSAL)
    return f"{year}: {head}", " ".join(text)
