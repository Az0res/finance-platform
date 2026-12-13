"""Page 4: Ticker Explorer — Table-first directory with optional deep-dive detail view."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.charts import PLOTLY_CONFIG, build_price_chart
from app.data_access import (
    load_meme_rockets,
    load_ticker_daily_indicators,
    load_ticker_intraday_5m,
    load_ticker_table,
    load_triggered_signals,
)
from app.ui_components import (
    format_market_cap,
    render_ai_research_panel,
    render_notebook_download_button,
    render_yahoo_finance_button,
    strategy_label,
    trigger_label,
    yahoo_finance_url,
)
from platform_core.config import AppConfig


def _render_ticker_detail(cfg: AppConfig, row: dict) -> None:
    ticker = str(row["ticker"])
    ind = load_ticker_daily_indicators(cfg, ticker)

    st.divider()
    h1, h2, h3 = st.columns([3, 1.3, 1.4])
    h1.subheader(f"{ticker} — {row.get('name') or ticker}")
    with h2:
        render_yahoo_finance_button(ticker, label="🔗 Yahoo Finance")
    with h3:
        render_notebook_download_button(ticker=ticker, signal=None, key=f"te_nb_{ticker}")

    # Company & Meme metrics strip
    k1, k2, k3, k4, k5 = st.columns(5)
    latest_px = float(ind["close"].iloc[-1]) if not ind.empty else row.get("latest_close")
    k1.metric(
        "Latest Close",
        f"{float(latest_px):.2f} {row.get('currency') or ''}".strip() if pd.notna(latest_px) else "n/a",
        f"{float(row['change_1d_pct']):+.2f}%" if pd.notna(row.get("change_1d_pct")) else None,
    )
    k2.metric("Market Cap", format_market_cap(row.get("market_cap")), str(row.get("market_cap_tier") or ""))
    k3.metric("Float Shares", format_market_cap(row.get("float_shares")))
    sp = row.get("short_percent_of_float")
    k4.metric("Short % Float", f"{float(sp):.1%}" if pd.notna(sp) else "n/a")
    rvol = float(ind["rvol"].iloc[-1]) if not ind.empty and pd.notna(ind["rvol"].iloc[-1]) else row.get("rvol")
    k5.metric("Latest RVOL", f"{float(rvol):.2f}x" if pd.notna(rvol) else "n/a")

    # Chart overlays
    t1, t2, t3, t4, t5 = st.columns([1, 1, 1, 1, 1.5])
    show_bb = t1.checkbox("Bollinger Bands", value=True, key=f"te_bb_{ticker}")
    show_ichi = t2.checkbox("Ichimoku Cloud", value=True, key=f"te_ichi_{ticker}")
    show_ema = t3.checkbox("EMA 10", value=True, key=f"te_ema_{ticker}")
    show_chikou = t4.checkbox("Chikou (visual)", value=False, key=f"te_chikou_{ticker}")
    lookback = t5.slider("Daily bars", 60, 260, 140, 20, key=f"te_lb_{ticker}")

    timeframe = st.radio(
        "Timeframe",
        ["Daily Bars", "5-Minute Intraday"],
        horizontal=True,
        label_visibility="collapsed",
        key=f"te_tf_{ticker}",
    )
    if timeframe == "Daily Bars":
        fig = build_price_chart(
            ind.tail(lookback),
            ticker=ticker,
            show_bollinger=show_bb,
            show_ichimoku=show_ichi,
            show_emas=show_ema,
            show_chikou=show_chikou,
            title_suffix="Daily",
        )
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)
    else:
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
            st.plotly_chart(fig_5m, use_container_width=True, config=PLOTLY_CONFIG)

    st.subheader(f"Ad-Hoc AI Research & Sentiment — {ticker}")
    render_ai_research_panel(ticker=ticker, cfg=cfg, signal_id=None, key_prefix="te")

    all_sigs = load_triggered_signals(cfg, status=None)
    if not all_sigs.empty:
        t_sigs = all_sigs[all_sigs["ticker"] == ticker].copy()
        if not t_sigs.empty:
            t_sigs["Strategy"] = t_sigs["strategy_id"].map(strategy_label)
            t_sigs["Trigger"] = t_sigs["trigger_type"].map(trigger_label)
            st.subheader(f"Recent Triggered Signals for {ticker}")
            st.dataframe(
                t_sigs[["triggered_at", "Strategy", "Trigger", "rank", "score", "entry_price", "status"]],
                use_container_width=True,
                hide_index=True,
            )


def render(cfg: AppConfig) -> None:
    st.title("Ticker Explorer")
    st.caption(
        "Browse and filter all tracked tickers. Select a row (or pick a ticker below) "
        "to open its interactive chart, AI research, and Yahoo Finance link."
    )

    df = load_ticker_table(cfg)
    if df.empty:
        st.warning("No curated ticker data found. Run `python -m platform_core.ingest` first.")
        return

    # Join historical Meme Rockets tag if available
    rockets = load_meme_rockets(cfg)
    if not rockets.empty:
        r_map = {
            str(r["ticker"]): f"🚀 +{float(r['peak_15d_gain_pct']):.0f}%"
            for _, r in rockets.iterrows()
        }
        df["meme_tag"] = [r_map.get(str(t), "") for t in df["ticker"]]
    else:
        df["meme_tag"] = ""

    # Filter bar
    f1, f2, f3, f4 = st.columns([1.8, 1.3, 1.3, 1.2])
    query = f1.text_input("Search ticker or name", placeholder="e.g. MEME, ROLR, RR.L...").strip().lower()
    markets = sorted(df["market"].dropna().unique().tolist())
    sel_markets = f2.multiselect("Market", markets, default=markets)
    tiers = sorted(df["market_cap_tier"].dropna().unique().tolist())
    sel_tiers = f3.multiselect("Cap Tier", tiers, default=tiers)
    rockets_only = f4.checkbox("🚀 Meme Rockets only", value=False, help="Show tickers with clean >= +100% 15d historical runs")

    sub = df[df["market"].isin(sel_markets) & df["market_cap_tier"].isin(sel_tiers)].copy()
    if rockets_only:
        sub = sub[sub["meme_tag"] != ""]
    if query:
        mask = (
            sub["ticker"].str.lower().str.contains(query, na=False)
            | sub["name"].str.lower().str.contains(query, na=False)
        )
        sub = sub[mask]

    if sub.empty:
        st.info("No tickers match the current filters.")
        return

    sub = sub.reset_index(drop=True)
    if "market_cap_fmt" not in sub.columns:
        sub["market_cap_fmt"] = sub["market_cap"].map(format_market_cap)
    if "short_pct_display" not in sub.columns:
        sub["short_pct_display"] = (sub["short_percent_of_float"] * 100.0).round(1)
    if "yahoo_url" not in sub.columns:
        sub["yahoo_url"] = sub["ticker"].map(yahoo_finance_url)

    display_cols = [
        "ticker",
        "meme_tag",
        "name",
        "market",
        "market_cap_tier",
        "market_cap_fmt",
        "latest_close",
        "currency",
        "change_1d_pct",
        "rvol",
        "short_pct_display",
        "sector",
        "yahoo_url",
    ]

    # Paginate table & dropdown to 200 rows/page so WebSocket payload stays tiny (~95% smaller)
    page_size = 200
    total_matches = len(sub)
    total_pages = max(1, (total_matches + page_size - 1) // page_size)
    hdr_l, hdr_r = st.columns([3, 1.2])
    page_num = 1
    if total_pages > 1:
        page_num = int(
            hdr_r.number_input(
                f"Page (1–{total_pages})",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
                key="te_page",
            )
        )
    start_idx = (page_num - 1) * page_size
    page_df = sub.iloc[start_idx : start_idx + page_size].reset_index(drop=True)
    hdr_l.markdown(
        f"**Showing {start_idx + 1}–{start_idx + len(page_df)} of {total_matches:,} ticker(s)** "
        "— click any row to inspect details"
    )

    event = st.dataframe(
        page_df[display_cols],
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", width="small"),
            "meme_tag": st.column_config.TextColumn("Rocket", width="small"),
            "name": st.column_config.TextColumn("Company Name"),
            "market": st.column_config.TextColumn("Market", width="small"),
            "market_cap_tier": st.column_config.TextColumn("Cap Tier", width="small"),
            "market_cap_fmt": st.column_config.TextColumn("Market Cap", width="small"),
            "latest_close": st.column_config.NumberColumn("Close", format="%.2f"),
            "currency": st.column_config.TextColumn("CCY", width="small"),
            "change_1d_pct": st.column_config.NumberColumn("1d %", format="%+.2f%%"),
            "rvol": st.column_config.NumberColumn("RVOL", format="%.2fx"),
            "short_pct_display": st.column_config.NumberColumn("Short %", format="%.1f%%"),
            "sector": st.column_config.TextColumn("Sector"),
            "yahoo_url": st.column_config.LinkColumn("Yahoo Finance", display_text="Open ↗"),
        },
    )

    # Determine selected ticker either from row click OR quick action bar
    selected_ticker: str | None = None
    sel_rows = event.selection.rows if event and hasattr(event, "selection") else []
    if sel_rows:
        selected_ticker = str(page_df.iloc[sel_rows[0]]["ticker"])
        st.session_state["explorer_detail_ticker"] = selected_ticker

    # Compact action bar for explicit detail inspect + Yahoo Finance link
    bar1, bar2, bar3, bar4 = st.columns([2.2, 1.3, 1.4, 1.4])
    tickers_list = page_df["ticker"].tolist()
    name_map = dict(zip(tickers_list, page_df["name"].tolist()))
    current_pick = st.session_state.get("explorer_detail_ticker")
    pick_idx = tickers_list.index(current_pick) if current_pick in tickers_list else 0
    picked = bar1.selectbox(
        "Selected ticker",
        options=tickers_list,
        index=pick_idx,
        label_visibility="collapsed",
        format_func=lambda t: f"{t} — {name_map.get(t, t)}",
    )
    if bar2.button("🔍 Inspect Details", type="primary"):
        st.session_state["explorer_detail_ticker"] = picked
        st.session_state["explorer_show_detail"] = True
    with bar3:
        render_yahoo_finance_button(picked, label="🔗 Yahoo Finance")
    if st.session_state.get("explorer_show_detail") or sel_rows:
        if bar4.button("✖ Hide Details"):
            st.session_state["explorer_show_detail"] = False
            st.session_state.pop("explorer_detail_ticker", None)
            st.rerun()

    # Show deep-dive panel ONLY when a row was clicked or "Inspect Details" was pressed
    # (or when jumping directly from Historical Meme Rockets Archive)
    active_ticker = selected_ticker or (
        st.session_state.get("explorer_detail_ticker") if st.session_state.get("explorer_show_detail") else None
    )
    if active_ticker and active_ticker in set(df["ticker"]):
        row = df[df["ticker"] == active_ticker].iloc[0].to_dict()
        _render_ticker_detail(cfg, row)
