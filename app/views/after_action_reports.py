"""Page 3: After-Action Reports & Strategy KPIs."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.data_access import load_after_action_reports
from platform_core.backfill import run_historical_backfill, summarize_kpis
from platform_core.config import AppConfig


def render(cfg: AppConfig) -> None:
    st.title("After-Action Reports")
    st.caption(
        "Automatic hypothetical exit outcomes for completed signals, including MFE/MAE, "
        "exit rationale, holding duration, and strategy version."
    )

    reports = load_after_action_reports(cfg)

    col_btn, _ = st.columns([1.8, 4])
    if col_btn.button("⏪ Run / Refresh Historical Prefill"):
        with st.spinner("Walking historical daily bars to prefill After-Action Reports..."):
            stats = run_historical_backfill(cfg, lookback_days=250)
        st.success(
            f"Prefill complete: {stats.closed_reports} closed reports, "
            f"{stats.open_signals} open signals, {stats.active_setups} active setups."
        )
        st.rerun()

    if reports.empty:
        st.info("No closed after-action reports yet. Click **Run / Refresh Historical Prefill** above to populate baseline KPIs.")
        return

    # Filters
    f1, f2, f3, f4 = st.columns(4)
    scope = f1.selectbox("Source", ["All", "Live Only", "Historical Prefill Only"])
    strats = sorted(reports["strategy_id"].unique().tolist())
    ranks = ["strong", "medium", "low"]
    sel_strats = f2.multiselect("Strategy", strats, default=strats)
    sel_ranks = f3.multiselect("Rank", ranks, default=ranks)
    reasons = sorted(reports["exit_reason"].unique().tolist())
    sel_reasons = f4.multiselect("Exit Reason", reasons, default=reasons)

    df = reports[
        reports["strategy_id"].isin(sel_strats)
        & reports["rank"].isin(sel_ranks)
        & reports["exit_reason"].isin(sel_reasons)
    ]
    if scope == "Live Only":
        df = df[~df["is_historical_prefill"]]
    elif scope == "Historical Prefill Only":
        df = df[df["is_historical_prefill"]]

    if df.empty:
        st.warning("No reports match the selected filters.")
        return

    # KPI cards
    rets = df["return_pct"].astype(float)
    win_rate = float((rets > 0).mean() * 100.0)
    gross_win = float(rets[rets > 0].sum())
    gross_loss = abs(float(rets[rets < 0].sum()))
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Closed Signals", f"{len(df):,}")
    k2.metric("Win Rate", f"{win_rate:.1f}%")
    k3.metric("Avg Return", f"{rets.mean():+.2f}%")
    k4.metric("Avg MFE", f"{df['mfe_pct'].mean():+.1f}%", f"MAE {df['mae_pct'].mean():+.1f}%", delta_color="off")
    k5.metric("Profit Factor", f"{pf:.2f}" if pf != float("inf") else "∞")

    # Strategy / Rank KPI table
    st.subheader("KPI Summary by Strategy & Rank")
    kpi_df = summarize_kpis(cfg)
    if not kpi_df.empty:
        st.dataframe(kpi_df, use_container_width=True, hide_index=True)

    # Full table
    st.subheader("Completed Signals")
    display_cols = [
        "ticker",
        "strategy_id",
        "strategy_version",
        "rank",
        "trigger_type",
        "triggered_at",
        "entry_price",
        "exit_at",
        "exit_price",
        "exit_reason",
        "return_pct",
        "mfe_pct",
        "mae_pct",
        "holding_hours",
        "is_historical_prefill",
    ]
    st.dataframe(df[[c for c in display_cols if c in df.columns]], use_container_width=True, hide_index=True)

    # Quick jump into Signal Detail
    pick = st.selectbox(
        "Open a closed signal in Signal Detail",
        options=df["signal_id"].tolist(),
        format_func=lambda sid: (
            f"{df.loc[df['signal_id']==sid, 'ticker'].iloc[0]} | "
            f"{str(df.loc[df['signal_id']==sid, 'triggered_at'].iloc[0])[:10]} | "
            f"{float(df.loc[df['signal_id']==sid, 'return_pct'].iloc[0]):+.2f}% ({df.loc[df['signal_id']==sid, 'exit_reason'].iloc[0]})"
        ),
    )
    if st.button("🔍 Open Selected Signal Detail"):
        st.session_state["selected_signal_id"] = pick
        st.session_state["navigate_to"] = "signal_detail"
        st.rerun()
