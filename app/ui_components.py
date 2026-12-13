"""Reusable Streamlit UI widgets (AI Research action, .ipynb download, badges)."""
from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

import streamlit as st

from platform_core.config import AppConfig
from platform_core.notebook_gen import build_ticker_notebook_bytes
from platform_core.strategies.registry import get_strategy_display_name
from research.sentiment import ResearchResult, run_ticker_research

RANK_STYLES = {
    "strong": ("🟢 STRONG", "#1b5e20"),
    "medium": ("🟡 MEDIUM", "#e65100"),
    "low": ("⚪ LOW", "#546e7a"),
}

TRIGGER_LABELS = {
    "breakout": "Breakout",
    "pullback": "Pullback Bounce",
}

EXIT_REASON_LABELS = {
    "trailing_stop": "Trailing Stop",
    "max_holding_window": "Max Hold (Time Exit)",
    "momentum_fail": "Momentum Failure",
    "scale_out+trailing_stop": "Scale-Out + Trailing Stop",
    "scale_out+max_holding_window": "Scale-Out + Max Hold",
    "scale_out(1)+trailing_stop": "1x Scale-Out + Trailing Stop",
    "scale_out(2)+trailing_stop": "2x Scale-Out + Trailing Stop",
    "scale_out(1)+max_holding_window": "1x Scale-Out + Max Hold",
    "scale_out(2)+max_holding_window": "2x Scale-Out + Max Hold",
}


def rank_label(rank: str) -> str:
    return RANK_STYLES.get(str(rank).lower(), (str(rank).upper(), "#546e7a"))[0]


def strategy_label(strategy_id: str) -> str:
    return get_strategy_display_name(str(strategy_id))


def trigger_label(trigger_type: str) -> str:
    key = str(trigger_type).lower()
    return TRIGGER_LABELS.get(key, key.replace("_", " ").title())


def exit_reason_label(reason: str) -> str:
    key = str(reason)
    if key in EXIT_REASON_LABELS:
        return EXIT_REASON_LABELS[key]
    return key.replace("_", " ").replace("+", " + ").title()


def format_market_cap(val: Any) -> str:
    if val is None or val != val:
        return "n/a"
    v = float(val)
    if v >= 1e9:
        return f"{v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{v / 1e6:.0f}M"
    return f"{v:,.0f}"


def yahoo_finance_url(ticker: str) -> str:
    return f"https://finance.yahoo.com/quote/{quote(str(ticker), safe='')}"


def render_yahoo_finance_button(ticker: str, label: str = "🔗 Yahoo Finance") -> None:
    st.link_button(label, yahoo_finance_url(ticker))


def render_notebook_download_button(
    ticker: str,
    signal: dict[str, Any] | None = None,
    key: str = "",
    label: str = "📓 Download .ipynb",
) -> None:
    nb_bytes = build_ticker_notebook_bytes(ticker=ticker, signal=signal)
    fname = f"{ticker}_{signal['signal_id']}.ipynb" if signal else f"{ticker}_deep_dive.ipynb"
    st.download_button(
        label=label,
        data=nb_bytes,
        file_name=fname,
        mime="application/x-ipynb+json",
        key=key or f"dl_nb_{ticker}_{signal['signal_id'] if signal else 'exp'}",
    )


def _display_research_result(res: ResearchResult) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Sentiment", res.sentiment_label.upper())
    c2.metric("Hype / Attention", f"{res.hype_score:.1f} / 10")
    c3.metric("Provider", f"{res.provider} ({res.model})")

    st.markdown(res.summary_md)
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Key Catalysts**")
        for item in res.catalysts:
            st.markdown(f"- {item}")
    with col_b:
        st.markdown("**Key Risks**")
        for item in res.risks:
            st.markdown(f"- {item}")

    trends_url = res.sources.get("google_trends_url")
    if trends_url:
        st.caption(
            f"Sources: Reddit posts ({res.sources.get('reddit_posts', 0)}), "
            f"Yahoo News ({res.sources.get('yahoo_news', 0)}), "
            f"Options ({res.sources.get('options_status', 'n/a')}) · "
            f"[Open Google Trends]({trends_url})"
        )


def render_ai_research_panel(
    ticker: str,
    cfg: AppConfig,
    signal_id: str | None = None,
    key_prefix: str = "ai",
) -> None:
    """Render an on-demand AI Ticker Research & Sentiment button and result panel."""
    c1, c2, c3 = st.columns([2, 1.5, 1.5])
    with c2:
        include_opts = st.checkbox("Include live options", value=True, key=f"{key_prefix}_opts_{ticker}")
    with c3:
        fetch_live = st.checkbox("Fetch Reddit/News/Trends", value=True, key=f"{key_prefix}_live_{ticker}")
    with c1:
        clicked = st.button(
            f"🤖 Run AI Research ({ticker})",
            key=f"{key_prefix}_btn_{ticker}_{signal_id or 'none'}",
            type="secondary",
        )

    state_key = f"last_research_{key_prefix}_{ticker}_{signal_id or 'none'}"
    if clicked:
        with st.spinner(f"Gathering Reddit, news, Trends & synthesizing research for {ticker}..."):
            res = run_ticker_research(
                ticker=ticker,
                cfg=cfg,
                signal_id=signal_id,
                include_options=include_opts,
                fetch_live=fetch_live,
            )
            st.session_state[state_key] = res
            st.success("Research saved to Sentiment History.")

    if state_key in st.session_state:
        with st.container(border=True):
            _display_research_result(st.session_state[state_key])


def parse_json_safe(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not raw or raw != raw:
        return {}
    try:
        return json.loads(str(raw))
    except Exception:
        return {}
