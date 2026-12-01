"""
ui.py
-----
Shared UI kit: theme, layout helpers, badges, cards and session-state plumbing.

Keeping the styling here (instead of repeating CSS in eight page files) is what
makes the whole dashboard look like a single product.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import pandas as pd
import streamlit as st

APP_NAME = "FairLens"
TAGLINE = "Bias detection & mitigation toolkit for AI models"

STATUS_COLORS = {"ok": "#059669", "warn": "#d97706", "concern": "#dc2626",
                 "unknown": "#64748b"}
STATUS_TEXT = {"ok": "Within band", "warn": "Review", "concern": "Needs attention",
               "unknown": "Not computable"}
STATUS_BG = {"ok": "#ecfdf5", "warn": "#fffbeb", "concern": "#fef2f2",
             "unknown": "#f1f5f9"}

NAVY = "#0b1f3a"
BLUE = "#2563eb"
SLATE = "#64748b"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif; }
.stApp { background: #f6f8fb; }

/* ---------- layout ---------- */
/* the app header is sticky and ~64px tall: without this the first line of every
   page (the eyebrow) was clipped to a sliver behind it */
.block-container { padding-top: 4.4rem; padding-bottom: 3rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: rgba(246,248,251,.92); backdrop-filter: blur(6px); }
/* navigation is rendered by ui.sidebar_brand() so the brand sits above it */
[data-testid="stSidebarNav"] { display: none; }

/* ---------- header ---------- */
.fl-hero {
  background: linear-gradient(135deg, #0b1f3a 0%, #122c52 55%, #1d4ed8 130%);
  border-radius: 20px; padding: 34px 38px; color: #ffffff;
  box-shadow: 0 18px 40px -24px rgba(11,31,58,.65); margin-bottom: 26px;
}
.fl-hero h1 { font-size: 2.1rem; font-weight: 800; margin: 0 0 8px 0; letter-spacing: -.02em; }
.fl-hero p { color: #c7d6ef; margin: 0; font-size: 1.02rem; max-width: 780px; line-height: 1.55; }
.fl-eyebrow { text-transform: uppercase; letter-spacing: .16em; font-size: .68rem;
  font-weight: 700; color: #93c5fd; margin-bottom: 12px; }

.fl-page-title { font-size: 1.6rem; font-weight: 800; color:#0b1f3a; margin: 0 0 4px 0; letter-spacing: -.01em;}
.fl-page-sub { color:#64748b; font-size:.95rem; margin: 0 0 18px 0; max-width: 900px; line-height:1.5;}

/* ---------- cards ---------- */
.fl-card { background:#ffffff; border:1px solid #e6ecf4; border-radius:16px; padding:20px 22px;
  box-shadow: 0 1px 2px rgba(15,23,42,.04); margin-bottom: 6px; }
.fl-card h4 { margin:0 0 6px 0; font-size:.95rem; font-weight:700; color:#0b1f3a; }
.fl-card p { margin:0; color:#64748b; font-size:.86rem; line-height:1.6;
  overflow-wrap: break-word; word-break: normal; }
.fl-card h4 { overflow-wrap: break-word; }

/* ---------- metric tiles ---------- */
.fl-tiles { display:flex; gap:14px; flex-wrap:wrap; margin: 6px 0 4px 0; }
.fl-tile { flex:1 1 160px; background:#ffffff; border:1px solid #e6ecf4; border-radius:14px;
  padding:16px 18px; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.fl-tile .label { font-size:.72rem; text-transform:uppercase; letter-spacing:.09em;
  color:#64748b; font-weight:700; }
.fl-tile .value { font-size:1.55rem; font-weight:800; color:#0b1f3a; margin-top:6px;
  letter-spacing:-.02em; }
.fl-tile .note { font-size:.76rem; color:#94a3b8; margin-top:4px; }

/* ---------- badges ---------- */
.fl-badge { display:inline-block; padding:3px 10px; border-radius:999px; font-size:.72rem;
  font-weight:700; letter-spacing:.02em; }
.fl-chip { display:inline-block; padding:4px 11px; border-radius:999px; background:#eef2ff;
  color:#3730a3; font-size:.74rem; font-weight:600; margin-right:6px; }

/* ---------- callouts ---------- */
.fl-callout { border-left:4px solid #2563eb; background:#eff6ff; border-radius:10px;
  padding:14px 18px; color:#1e3a8a; font-size:.88rem; line-height:1.55; margin: 10px 0 16px 0;}
.fl-callout.warn { border-color:#d97706; background:#fffbeb; color:#78350f; }
.fl-callout.danger { border-color:#dc2626; background:#fef2f2; color:#7f1d1d; }
.fl-callout.ok { border-color:#059669; background:#ecfdf5; color:#065f46; }
.fl-callout b { font-weight:700; }

/* ---------- workflow steps ---------- */
.fl-flow { display:flex; gap:10px; flex-wrap:wrap; margin: 8px 0 18px 0; }
.fl-step { flex:1 1 130px; background:#fff; border:1px solid #e6ecf4; border-radius:14px;
  padding:14px 16px; position:relative; }
.fl-step .n { font-size:.7rem; font-weight:800; color:#2563eb; letter-spacing:.1em; }
.fl-step .t { font-weight:700; color:#0b1f3a; font-size:.88rem; margin:4px 0 3px 0; }
.fl-step .d { color:#64748b; font-size:.76rem; line-height:1.45; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background: #0b1f3a; }
section[data-testid="stSidebar"] * { color:#dbe6f7; }
section[data-testid="stSidebar"] .fl-brand { display:flex; align-items:center; gap:10px;
  padding: 6px 0 18px 0; }
section[data-testid="stSidebar"] .fl-brand .mark { width:34px; height:34px; border-radius:10px;
  background: linear-gradient(135deg,#2563eb,#0d9488); display:flex; align-items:center;
  justify-content:center; font-weight:800; color:#fff; font-size:1rem; }
section[data-testid="stSidebar"] .fl-brand { flex-wrap: wrap; }
section[data-testid="stSidebar"] .fl-brand .name { font-weight:800; font-size:1.05rem; color:#fff; }
section[data-testid="stSidebar"] .fl-brand .tag { flex-basis:100%; font-size:.7rem;
  color:#8fa6c8; line-height:1.35; margin-top:1px; }
/* the blanket light-text rule above also hit widgets drawn on white surfaces
   (selectboxes, number inputs): restore dark text there for contrast */
section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] [data-baseweb="input"] *,
section[data-testid="stSidebar"] [data-baseweb="popover"] *,
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea { color:#0b1f3a !important; }
section[data-testid="stSidebar"] [data-baseweb="select"] svg { fill:#475569 !important; }
section[data-testid="stSidebar"] [data-baseweb="tag"] span { color:#0b1f3a !important; }
section[data-testid="stSidebar"] label[data-testid="stWidgetLabel"] p { color:#c7d6ef; }
section[data-testid="stSidebar"] a { color:#c7d6ef !important; border-radius:8px; }
section[data-testid="stSidebar"] a:hover { background: rgba(255,255,255,.06); }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12); }
section[data-testid="stSidebar"] [data-testid="stPageLink"] { margin: 1px 0; }
section[data-testid="stSidebar"] [data-testid="stPageLink"] a {
  display:flex; align-items:center; gap:9px; padding:7px 10px;
  font-size:.88rem; font-weight:600; text-decoration:none; }
section[data-testid="stSidebar"] [data-testid="stPageLink"] a span[data-testid="stIconMaterial"],
 section[data-testid="stSidebar"] [data-testid="stPageLink"] a span[data-testid="stIconEmoji"]
 { font-size:.95rem; width:1.15rem; text-align:center; }
.fl-side-status { font-size:.74rem; line-height:1.6; color:#93a7c4; }

/* ---------- tables ---------- */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border:1px solid #e6ecf4; }

/* ---------- buttons ---------- */
.stButton > button { border-radius:10px; font-weight:600; border:1px solid #dbe3ef; }
.stButton > button[kind="primary"] { background:#1d4ed8; border-color:#1d4ed8; }

/* ---------- misc ---------- */
.fl-footer { color:#94a3b8; font-size:.76rem; text-align:center; padding-top:26px; }
h2, h3 { color:#0b1f3a !important; letter-spacing:-.01em; }
/* Streamlit's default 36px h2 overwhelmed the page title on narrower windows */
h2 { font-size:1.32rem !important; font-weight:800 !important; margin:1.9rem 0 .6rem !important; }
h3 { font-size:1.05rem !important; font-weight:700 !important; margin:1.3rem 0 .5rem !important; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { line-height:1.62; }
[data-testid="stCaptionContainer"] p { line-height:1.5; }
</style>
"""


# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
def setup_page(title: str, icon: str = "⚖️") -> None:
    """Configure the page once, then inject the shared theme."""
    _FIG_COUNTER["n"] = 0
    st.set_page_config(
        page_title=f"{title} · {APP_NAME}",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    sidebar_brand()


NAV_ITEMS = [
    ("app.py", "Overview", "🏠"),
    ("pages/1_Dataset_Explorer.py", "Dataset Explorer", "📊"),
    ("pages/2_Model_Training.py", "Model Training", "🧪"),
    ("pages/3_Bias_Audit.py", "Bias Audit", "🔍"),
    ("pages/4_Bias_Mitigation.py", "Bias Mitigation", "🛠️"),
    ("pages/5_Comparison.py", "Comparison & Insights", "📈"),
    ("pages/6_NLP_Bias_Lab.py", "NLP Bias Lab", "🧠"),
    ("pages/7_Report_Export.py", "Report & Export", "📄"),
]


def sidebar_brand() -> None:
    """Brand block, page navigation and the current-state summary.

    Streamlit's automatic page list renders above anything we add, which pushed
    the brand to the middle of the sidebar and used raw file names as labels.
    It is hidden in the CSS and rebuilt here: brand first, then labelled links.
    """
    with st.sidebar:
        st.markdown(
            '<div class="fl-brand"><div class="mark">FL</div>'
            f'<div class="name">{APP_NAME}</div>'
            f'<div class="tag">{TAGLINE}</div></div>',
            unsafe_allow_html=True,
        )
        for page, label, icon in NAV_ITEMS:
            page_link(page, label=label, icon=icon)
        dataset = st.session_state.get("dataset_label")
        sensitive = st.session_state.get("sensitive_col")
        model = st.session_state.get("active_model_label")
        parts = [
            f"Dataset: <b>{dataset}</b>" if dataset else "Dataset: <i>none loaded</i>",
            f"Protected: <b>{sensitive}</b>" if sensitive else "Protected: <i>not selected</i>",
            f"Model: <b>{model}</b>" if model else "Model: <i>not trained</i>",
        ]
        st.divider()
        st.markdown(
            '<div class="fl-side-status">' + "<br>".join(parts) + "</div>",
            unsafe_allow_html=True,
        )


def page_header(title: str, subtitle: str, eyebrow: str = "") -> None:
    """Standard page title block."""
    eyebrow_html = f'<div class="fl-eyebrow">{eyebrow}</div>' if eyebrow else ""
    st.markdown(
        f'{eyebrow_html}<div class="fl-page-title">{title}</div>'
        f'<div class="fl-page-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def hero(title: str, body: str, eyebrow: str = "") -> None:
    """Large gradient banner used on the home page."""
    eyebrow_html = f'<div class="fl-eyebrow">{eyebrow}</div>' if eyebrow else ""
    st.markdown(
        f'<div class="fl-hero">{eyebrow_html}<h1>{title}</h1><p>{body}</p></div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Components
# --------------------------------------------------------------------------- #
def fmt(value, digits: int = 3, pct: bool = False, signed: bool = False) -> str:
    """Format a number for display, tolerating None/NaN."""
    if value is None:
        return "–"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(f):
        return "–"
    if pct:
        return f"{f * 100:+.1f}%" if signed else f"{f * 100:.1f}%"
    return f"{f:+.{digits}f}" if signed else f"{f:.{digits}f}"


def badge(status: str) -> str:
    """Coloured HTML pill for a status key."""
    return (
        f'<span class="fl-badge" style="background:{STATUS_BG.get(status, "#f1f5f9")};'
        f'color:{STATUS_COLORS.get(status, SLATE)}">'
        f'{STATUS_TEXT.get(status, status)}</span>'
    )


def callout(body: str, kind: str = "info") -> None:
    """Coloured note box. kind: info | warn | danger | ok."""
    css = "" if kind == "info" else f" {kind}"
    st.markdown(f'<div class="fl-callout{css}">{body}</div>', unsafe_allow_html=True)


def tiles(items: Sequence[Dict[str, object]]) -> None:
    """Row of KPI tiles: [{'label','value','note'}]."""
    html = ['<div class="fl-tiles">']
    for item in items:
        note = item.get("note") or ""
        html.append(
            f'<div class="fl-tile"><div class="label">{item["label"]}</div>'
            f'<div class="value">{item["value"]}</div>'
            f'<div class="note">{note}</div></div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def card(title: str, body: str) -> None:
    st.markdown(
        f'<div class="fl-card"><h4>{title}</h4><p>{body}</p></div>',
        unsafe_allow_html=True,
    )


def workflow_steps(steps: Sequence[tuple]) -> None:
    """Numbered process strip: [(title, description), ...]."""
    html = ['<div class="fl-flow">']
    for i, (title, desc) in enumerate(steps, start=1):
        html.append(
            f'<div class="fl-step"><div class="n">STEP {i}</div>'
            f'<div class="t">{title}</div><div class="d">{desc}</div></div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def footer() -> None:
    st.markdown(
        f'<div class="fl-footer">{APP_NAME} · academic fairness toolkit · '
        "results are computed from the loaded data, not stored values</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Streamlit version compatibility
# --------------------------------------------------------------------------- #
def _st_version() -> tuple:
    try:
        return tuple(int(p) for p in st.__version__.split(".")[:2])
    except Exception:  # noqa: BLE001
        return (1, 0)


def wide() -> Dict[str, object]:
    """Width kwarg that works on both old and new Streamlit releases."""
    return {"width": "stretch"} if _st_version() >= (1, 49) else {"use_container_width": True}


# Streamlit derives a chart's internal id from its parameters, so two identical
# figures (e.g. two models that predict the same way on a tiny file) collide and
# raise StreamlitDuplicateElementId. A stable per-run counter keeps them apart.
_FIG_COUNTER = {"n": 0}


def show_fig(fig) -> None:
    """Render a plotly figure at full width with a unique key."""
    _FIG_COUNTER["n"] += 1
    st.plotly_chart(fig, key=f"fl-fig-{_FIG_COUNTER['n']}", **wide(),
                    config={"displayModeBar": False})


def show_df(frame: pd.DataFrame, height: Optional[int] = None, hide_index: bool = True) -> None:
    """Render a dataframe with the shared styling."""
    if frame is None or len(frame) == 0:
        st.info("Nothing to show yet.")
        return
    kwargs = {"hide_index": hide_index, **wide()}
    if height:
        st.dataframe(frame, height=height, **kwargs)
    else:
        st.dataframe(frame, **kwargs)


# --------------------------------------------------------------------------- #
# Session-state guards
# --------------------------------------------------------------------------- #
def page_link(page: str, label: str, icon: Optional[str] = None) -> None:
    """Navigation link that degrades to text if the page registry is absent.

    ``st.page_link`` requires the *main* script's page registry. That is the
    normal case when the app is started with ``streamlit run app.py``, but the
    same page module can also be executed on its own (tests, AppTest). In that
    situation a plain caption is shown instead of raising.
    """
    try:
        if icon:
            st.page_link(page, label=label, icon=icon)
        else:
            st.page_link(page, label=label)
    except Exception:  # noqa: BLE001 - navigation is a convenience, never critical
        st.caption(f"→ {label}")


def flash(message: str, kind: str = "ok") -> None:
    """Queue a status message for the next run.

    The sidebar summary is drawn before a page stores its results, so a button
    that changes session state has to rerun the script to show the new values;
    the message would be lost in that rerun, hence the queue.
    """
    st.session_state["_flash"] = (kind, message)


def show_flash() -> None:
    """Render (and clear) a message queued with :func:`flash`."""
    item = st.session_state.pop("_flash", None)
    if not item:
        return
    kind, message = item
    if kind == "error":
        st.error(message)
    elif kind == "warn":
        st.warning(message)
    else:
        st.success(message)


def has(*keys: str) -> bool:
    return all(st.session_state.get(k) is not None for k in keys)


def require(keys: Sequence[str], message: str, hint_page: str = "") -> bool:
    """If the workflow is not ready, show instructions and return False."""
    if has(*keys):
        return True
    st.markdown(f'<div class="fl-callout warn">{message}</div>', unsafe_allow_html=True)
    if hint_page:
        page_link(hint_page, label="Go to the previous step →")
    return False


def clear_workflow(keep_dataset: bool = True) -> None:
    """Reset downstream results (used when the dataset/split changes)."""
    keys = [
        "prepared", "baseline_models", "baseline_audits", "active_model",
        "active_model_label", "mitigation_results", "comparison_frame",
        "audit_selected", "audit_privileged",
    ]
    if not keep_dataset:
        keys += ["dataset_spec", "dataset_label", "frame", "target_col",
                 "target_name", "sensitive_col",
                 "privileged_value", "feature_cols", "positive_label"]
    for key in keys:
        st.session_state.pop(key, None)
