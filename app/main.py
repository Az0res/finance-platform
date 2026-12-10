"""Streamlit entry point for finance-platform."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from app.data_access import load_active_setups, load_triggered_signals
from app.views import (
    after_action_reports,
    sentiment_history,
    setup_monitor,
    signal_detail,
    strategy_guide,
    ticker_explorer,
    triggered_suggestions,
)
from platform_core.config import load_config

st.set_page_config(
    page_title="finance-platform — Meme & Momentum Scanner",
    page_icon="📈",
    layout="wide",
)

cfg = load_config()

# Sidebar status + opt-in Debug toggle (Setup Monitor hidden by default)
with st.sidebar:
    st.markdown("## 📈 finance-platform")
    st.caption(f"Analytics: `{cfg.paths.analytics_dir}`")
    show_debug = st.toggle(
        "Show Setup Monitor (Debug)",
        value=False,
        help="Reveal internal Stage 2 latent setups (hidden by default so only triggered signals appear).",
    )
    open_sigs = load_triggered_signals(cfg, status="open")
    active_setups = load_active_setups(cfg)
    st.divider()
    st.caption(f"Open Triggered Signals: **{len(open_sigs)}**")
    st.caption(f"Arming Latent Setups: **{len(active_setups)}**")

pages = [
    st.Page(lambda: triggered_suggestions.render(cfg), title="Triggered Suggestions", icon="🎯", url_path="suggestions", default=True),
    st.Page(lambda: signal_detail.render(cfg), title="Signal Detail", icon="🔍", url_path="signal-detail"),
    st.Page(lambda: after_action_reports.render(cfg), title="After-Action Reports", icon="📊", url_path="after-action"),
    st.Page(lambda: ticker_explorer.render(cfg), title="Ticker Explorer", icon="🧭", url_path="explorer"),
    st.Page(lambda: sentiment_history.render(cfg), title="Sentiment History", icon="🤖", url_path="sentiment"),
    st.Page(lambda: strategy_guide.render(cfg), title="Strategy Guide", icon="📚", url_path="guide"),
]
if show_debug:
    pages.append(
        st.Page(lambda: setup_monitor.render(cfg), title="Setup Monitor (Debug)", icon="🛠️", url_path="setup-monitor")
    )

nav = st.navigation(pages)

# Handle programmatic jump to Signal Detail from Suggestions / After-Action buttons
target = st.session_state.pop("navigate_to", None)
if target == "signal_detail":
    st.switch_page(pages[1])

nav.run()
