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

    # Full table (capped to most recent 500 rows for fast browser rendering)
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
    shown = df.head(500).reset_index(drop=True)
    if len(df) > len(shown):
        st.caption(f"Showing the {len(shown)} most recent closed signals out of {len(df):,} matching filters.")
    event = st.dataframe(
        shown[[c for c in display_cols if c in shown.columns]],
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
    )

    # Quick jump into Signal Detail (O(1) label map; supports row click or dropdown)
    sel_rows = event.selection.rows if event and hasattr(event, "selection") else []
    top_pick_df = shown.head(200)
    label_map = {
        str(r["signal_id"]): (
            f"{r['ticker']} | {str(r['triggered_at'])[:10]} | "
            f"{float(r['return_pct']):+.2f}% ({r['exit_reason']})"
        )
        for _, r in top_pick_df.iterrows()
    }
    pick_options = list(label_map.keys())
    default_idx = 0
    if sel_rows:
        clicked_id = str(shown.iloc[sel_rows[0]]["signal_id"])
        if clicked_id not in label_map:
            r = shown.iloc[sel_rows[0]]
            label_map[clicked_id] = (
                f"{r['ticker']} | {str(r['triggered_at'])[:10]} | "
                f"{float(r['return_pct']):+.2f}% ({r['exit_reason']})"
            )
            pick_options.insert(0, clicked_id)
        default_idx = pick_options.index(clicked_id)

    pick = st.selectbox(
        "Open a closed signal in Signal Detail (click a table row or pick from recent 200)",
        options=pick_options,
        index=default_idx,
        format_func=lambda sid: label_map.get(sid, sid),
    )
    if st.button("🔍 Open Selected Signal Detail"):
        st.session_state["selected_signal_id"] = pick
        st.session_state["navigate_to"] = "signal_detail"
        st.rerun()
