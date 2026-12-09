"""Page 4: Ticker Explorer (All ~9,110 US/EU tickers with Derek Banas charts & AI Research)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.charts import build_price_chart
from app.data_access import (
    load_ticker_daily_indicators,
    load_ticker_intraday_5m,
    load_ticker_meta,
    load_triggered_signals,
)
from app.ui_components import (
    format_market_cap,
    render_ai_research_panel,
    render_notebook_download_button,
)
from platform_core.config import AppConfig


def render(cfg: AppConfig) -> None:
    st.title("Ticker Explorer")
    meta_df = load_ticker_meta(cfg)
    if meta_df.empty:
        st.warning("No curated ticker metadata found. Run `python -m platform_core.ingest` first.")
        return

    c_mkt, c_tier, c_tk = st.columns([1.2, 1.2, 2.6])
    markets = sorted(meta_df["market"].dropna().unique().tolist())
    sel_markets = c_mkt.multiselect("Market", markets, default=markets)
    tiers = sorted(meta_df["market_cap_tier"].dropna().unique().tolist())
    sel_tiers = c_tier.multiselect("Cap Tier", tiers, default=tiers)

    sub = meta_df[
        meta_df["market"].isin(sel_markets)
        & meta_df["market_cap_tier"].isin(sel_tiers)
    ]
    if sub.empty:
        st.info("No tickers match the current filters.")
        return

    labels = {
        r["ticker"]: f"{r['ticker']} — {r.get('name') or r['ticker']} ({r.get('market', '')}, {r.get('market_cap_tier', '')})"
        for _, r in sub.iterrows()
    }
    ticker = c_tk.selectbox(
        "Select Ticker",
        options=sub["ticker"].tolist(),
        format_func=lambda t: labels.get(t, t),
    )

    m = sub[sub["ticker"] == ticker].iloc[0].to_dict()
    ind = load_ticker_daily_indicators(cfg, ticker)

    # Company & Meme metrics strip
    k1, k2, k3, k4, k5 = st.columns(5)
    latest_px = float(ind["close"].iloc[-1]) if not ind.empty else None
    k1.metric("Latest Close", f"{latest_px:.2f} {m.get('currency') or ''}".strip() if latest_px else "n/a")
    k2.metric("Market Cap", format_market_cap(m.get("market_cap")), str(m.get("market_cap_tier") or ""))
    k3.metric("Float Shares", format_market_cap(m.get("float_shares")))
    sp = m.get("short_percent_of_float")
    k4.metric("Short % Float", f"{float(sp):.1%}" if pd.notna(sp) else "n/a")
    rvol = float(ind["rvol"].iloc[-1]) if not ind.empty and pd.notna(ind["rvol"].iloc[-1]) else None
    k5.metric("Latest RVOL", f"{rvol:.2f}x" if rvol is not None else "n/a")

    # Chart overlays
    t1, t2, t3, t4, t5 = st.columns([1, 1, 1, 1, 1.5])
    show_bb = t1.checkbox("Bollinger Bands", value=True, key="te_bb")
    show_ichi = t2.checkbox("Ichimoku Cloud", value=True, key="te_ichi")
    show_ema = t3.checkbox("EMA 10", value=True, key="te_ema")
    show_chikou = t4.checkbox("Chikou (visual)", value=False, key="te_chikou")
    lookback = t5.slider("Daily bars", 60, 260, 140, 20, key="te_lb")

    tab_daily, tab_5m = st.tabs(["Daily Bars", "5-Minute Intraday"])
    with tab_daily:
        fig = build_price_chart(
            ind.tail(lookback),
            ticker=ticker,
            show_bollinger=show_bb,
            show_ichimoku=show_ichi,
            show_emas=show_ema,
            show_chikou=show_chikou,
            title_suffix="Daily",
        )
        st.plotly_chart(fig, use_container_width=True)
    with tab_5m:
        bars_5m = load_ticker_intraday_5m(cfg, ticker)
        if bars_5m.empty:
            st.info(f"No 5-minute intraday parquet bars found for {ticker}.")
        else:
            fig_5m = build_price_chart(
                bars_5m.tail(200),
                ticker=ticker,
                show_bollinger=False,
                show_ichimoku=False,
                show_emas=False,
                title_suffix="5-Minute Intraday",
            )
            st.plotly_chart(fig_5m, use_container_width=True)

    # Actions
    render_notebook_download_button(ticker=ticker, signal=None, key=f"te_nb_{ticker}")

    st.subheader(f"Ad-Hoc AI Research & Sentiment — {ticker}")
    render_ai_research_panel(ticker=ticker, cfg=cfg, signal_id=None, key_prefix="te")

    # Past signals for this ticker
    all_sigs = load_triggered_signals(cfg, status=None)
    if not all_sigs.empty:
        t_sigs = all_sigs[all_sigs["ticker"] == ticker]
        if not t_sigs.empty:
            st.subheader(f"Recent Triggered Signals for {ticker}")
            st.dataframe(
                t_sigs[["triggered_at", "strategy_id", "trigger_type", "rank", "score", "entry_price", "status"]],
                use_container_width=True,
                hide_index=True,
            )
