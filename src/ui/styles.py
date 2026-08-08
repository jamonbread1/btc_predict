"""Mobile-first dark theme for Streamlit terminal.

CSS 必须通过 components.html / st.html 注入，不能走 st.markdown：
Markdown 会把 #MainMenu 等选择器当成标题，导致整段 CSS 变成页面正文。
"""
from __future__ import annotations

import streamlit as st

_CSS = r"""
:root {
    --bg: #070B12;
    --surface: #0F1623;
    --surface-2: #162033;
    --border: rgba(255,255,255,0.14);
    --text: #F8FAFC;
    --muted: #CBD5E1;
    --green: #00D68F;
    --green-dark: #007A52;
    --red: #FF6B7A;
    --amber: #F5D76E;
    --cyan: #22D3EE;
    --radius: 12px;
}

html, body, .stApp {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
}

div[data-testid="stToolbar"],
div[data-testid="stDecoration"],
div[data-testid="stStatusWidget"],
footer,
.stAppDeployButton {
    display: none !important;
    visibility: hidden !important;
}
header[data-testid="stHeader"] {
    display: none !important;
}
.stApp > header {
    display: none !important;
}

section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1rem !important;
    padding-bottom: 2rem !important;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] .stMarkdown {
    color: var(--text) !important;
}
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] small {
    color: var(--muted) !important;
}

.block-container {
    padding-top: 0.75rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
    max-width: 1400px;
}

div[data-testid="metric-container"],
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, var(--surface-2), var(--surface));
    border: 1px solid var(--border);
    padding: 12px 14px !important;
    border-radius: var(--radius);
    box-shadow: 0 2px 12px rgba(0,0,0,0.35);
}
div[data-testid="stMetric"] label {
    color: var(--muted) !important;
    font-size: 12px !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    font-size: 1.15rem !important;
    font-weight: 700 !important;
    color: var(--text) !important;
}
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: var(--muted) !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: var(--surface);
    padding: 6px;
    border-radius: 10px;
    border: 1px solid var(--border);
    overflow-x: auto;
    flex-wrap: nowrap !important;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
}
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
.stTabs [data-baseweb="tab"] {
    height: 40px;
    white-space: nowrap;
    background: transparent;
    border-radius: 8px;
    color: var(--muted) !important;
    font-size: 13px;
    font-weight: 600;
    padding: 0 12px !important;
    flex-shrink: 0;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0,214,143,0.25), rgba(34,211,238,0.15)) !important;
    color: #00D68F !important;
    border: 1px solid rgba(0,214,143,0.5) !important;
}

/* Buttons: high contrast */
.stButton > button,
button[kind="secondary"],
div[data-testid="stButton"] > button {
    border-radius: 10px !important;
    font-weight: 700 !important;
    min-height: 44px !important;
    font-size: 14px !important;
    background: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(255,255,255,0.22) !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.35) !important;
}
.stButton > button:hover,
button[kind="secondary"]:hover,
div[data-testid="stButton"] > button:hover {
    background: #334155 !important;
    color: #FFFFFF !important;
    border-color: rgba(255,255,255,0.35) !important;
}
.stButton > button:focus,
.stButton > button:active {
    color: #FFFFFF !important;
    box-shadow: 0 0 0 2px rgba(0,214,143,0.35) !important;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"],
button[kind="primary"] {
    background: linear-gradient(135deg, #00E5A0, #00B87A) !important;
    color: #04120c !important;
    border: none !important;
    font-weight: 800 !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="baseButton-primary"]:hover,
button[kind="primary"]:hover {
    background: linear-gradient(135deg, #2EFFC0, #00D68F) !important;
    color: #02100a !important;
}

.stDownloadButton > button {
    background: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(255,255,255,0.22) !important;
    font-weight: 700 !important;
}

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #0B1220 !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(255,255,255,0.18) !important;
    border-radius: 10px !important;
}
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #94A3B8 !important;
}
.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stSlider label,
.stRadio label,
.stToggle label {
    color: var(--text) !important;
    font-weight: 600 !important;
}

[data-baseweb="select"] > div,
.stSelectbox > div > div {
    background-color: #0B1220 !important;
    color: #F8FAFC !important;
    border-radius: 10px !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] div {
    color: #F8FAFC !important;
}

.streamlit-expanderHeader,
[data-testid="stExpander"] summary {
    color: var(--text) !important;
    font-weight: 600 !important;
}

div[data-testid="stAlert"] {
    color: var(--text) !important;
}

.ai-banner-up, .ai-banner-down, .ai-banner-neutral, .ai-trap-warning, .panel-card {
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 12px;
    font-weight: 600;
    font-size: 14px;
    line-height: 1.45;
    word-break: break-word;
}
.ai-banner-up {
    background: linear-gradient(90deg, rgba(0,214,143,0.22), rgba(0,214,143,0.06));
    border-left: 4px solid var(--green);
    color: #5CFFC4;
}
.ai-banner-down {
    background: linear-gradient(90deg, rgba(255,107,122,0.22), rgba(255,107,122,0.06));
    border-left: 4px solid var(--red);
    color: #FFB0B8;
}
.ai-banner-neutral {
    background: linear-gradient(90deg, rgba(245,215,110,0.22), rgba(245,215,110,0.06));
    border-left: 4px solid var(--amber);
    color: #FFE9A0;
}
.ai-trap-warning {
    background: linear-gradient(90deg, rgba(255,107,122,0.28), rgba(255,107,122,0.08));
    border: 1px solid var(--red);
    color: #FFC0C6;
}
.panel-card {
    background: linear-gradient(145deg, var(--surface-2), var(--surface));
    border: 1px solid var(--border);
    color: var(--text);
    font-weight: 500;
}
.topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    padding: 10px 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin-bottom: 12px;
}
.topbar-title { font-size: 16px; font-weight: 750; color: var(--text); }
.topbar-sub { font-size: 12px; color: var(--muted); }
.status-on { color: var(--green); font-weight: 700; }
.status-off { color: var(--muted); font-weight: 600; }
.section-title {
    font-size: 15px;
    font-weight: 700;
    color: var(--text);
    margin: 8px 0 10px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
}
.chip {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    margin-right: 6px;
    background: rgba(0,214,143,0.2);
    color: #5CFFC4;
    border: 1px solid rgba(0,214,143,0.45);
}
.chip-warn {
    background: rgba(245,215,110,0.2);
    color: #FFE9A0;
    border-color: rgba(245,215,110,0.45);
}
.chip-err {
    background: rgba(255,107,122,0.2);
    color: #FFB0B8;
    border-color: rgba(255,107,122,0.45);
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 0.6rem !important;
        padding-right: 0.6rem !important;
        padding-top: 0.5rem !important;
    }
    .topbar-title { font-size: 14px; }
    .topbar-sub { font-size: 11px; width: 100%; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 1rem !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 12px;
        height: 38px;
        padding: 0 10px !important;
    }
    .stButton > button {
        min-height: 48px !important;
        font-size: 14px !important;
    }
    [data-testid="stHorizontalBlock"] { gap: 0.4rem !important; }
    .ai-banner-up, .ai-banner-down, .ai-banner-neutral, .ai-trap-warning {
        font-size: 13px;
        padding: 10px 12px;
    }
}

@media (max-width: 480px) {
    .topbar-title { font-size: 13px; }
    .stTabs [data-baseweb="tab"] {
        font-size: 11px;
        padding: 0 8px !important;
    }
}

.js-plotly-plot, .plotly, .plot-container {
    width: 100% !important;
}
"""


def inject_custom_css() -> None:
    """注入主题 CSS。优先 st.html，其次 components.html，避免 Markdown 解析 # 选择器。"""
    payload = f"<style>\n{_CSS}\n</style>"

    if hasattr(st, "html"):
        try:
            st.html(payload)
            return
        except Exception:
            pass

    try:
        import streamlit.components.v1 as components

        components.html(payload, height=0, width=0)
        return
    except Exception:
        pass

    st.markdown(payload, unsafe_allow_html=True)
