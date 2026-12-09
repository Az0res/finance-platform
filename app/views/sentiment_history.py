"""Page 5: Historic Ad-Hoc AI Sentiment & Research Results."""
from __future__ import annotations

import streamlit as st

from app.data_access import load_sentiment_history
from app.ui_components import parse_json_safe, render_ai_research_panel
from platform_core.config import AppConfig


def render(cfg: AppConfig) -> None:
    st.title("Sentiment & AI Research History")
    st.caption("Every ad-hoc AI research run from Suggestions, Signal Detail, or Ticker Explorer is saved here.")

    # Quick ad-hoc run directly from this page
    with st.expander("➕ Run a New Ad-Hoc Ticker Research Query"):
        custom_ticker = st.text_input("Ticker symbol (e.g. MEME, GME, RR.L)", value="MEME").strip().upper()
        if custom_ticker:
            render_ai_research_panel(ticker=custom_ticker, cfg=cfg, signal_id=None, key_prefix="hist_new")

    df = load_sentiment_history(cfg)
    if df.empty:
        st.info("No saved AI sentiment queries yet. Run one from Triggered Suggestions, Ticker Explorer, or above.")
        return

    f1, f2 = st.columns(2)
    tickers = sorted(df["ticker"].unique().tolist())
    labels = sorted(df["sentiment_label"].dropna().unique().tolist())
    sel_tickers = f1.multiselect("Filter Ticker", tickers, default=tickers)
    sel_labels = f2.multiselect("Filter Sentiment", labels, default=labels)

    sub = df[df["ticker"].isin(sel_tickers) & df["sentiment_label"].isin(sel_labels)]
    st.metric("Saved Research Queries", len(sub))

    for _, row in sub.iterrows():
        catalysts = parse_json_safe(row.get("catalysts_json")) or []
        risks = parse_json_safe(row.get("risks_json")) or []
        sources = parse_json_safe(row.get("sources_json")) or {}

        with st.container(border=True):
            c1, c2, c3 = st.columns([2.5, 1.2, 1.3])
            c1.markdown(
                f"### {row['ticker']} · `{str(row['sentiment_label']).upper()}`  \n"
                f"Queried `{str(row['created_at'])[:16]} UTC` via `{row['provider']}` (`{row['model']}`)"
            )
            c2.metric("Hype Score", f"{float(row['hype_score'] or 0):.1f} / 10")
            c3.markdown(f"**Signal ID:** `{row['signal_id'] or 'ad-hoc'}`")

            st.markdown(row.get("summary_md") or "")
            col_a, col_b = st.columns(2)
            with col_a:
                if catalysts:
                    st.markdown("**Catalysts**")
                    for c in catalysts:
                        st.markdown(f"- {c}")
            with col_b:
                if risks:
                    st.markdown("**Risks**")
                    for r in risks:
                        st.markdown(f"- {r}")

            trends_url = sources.get("google_trends_url")
            if trends_url:
                st.caption(
                    f"Reddit: {sources.get('reddit_posts', 0)} · News: {sources.get('yahoo_news', 0)} · "
                    f"Options: {sources.get('options_status', 'n/a')} · [Google Trends]({trends_url})"
                )
