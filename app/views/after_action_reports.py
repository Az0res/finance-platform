"""Page 3: After-Action Reports & Strategy KPIs."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.data_access import load_after_action_reports, load_meme_rockets, load_ticker_table
from app.ui_components import (
    exit_reason_label,
    format_market_cap,
    render_yahoo_finance_button,
    strategy_label,
    trigger_label,
    yahoo_finance_url,
)
from platform_core.backfill import run_historical_backfill
from platform_core.config import AppConfig
from platform_core.meme_rockets import build_meme_rockets_catalog


def _build_cohort_table(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, grp in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rets = grp["return_pct"].astype(float)
        wins = rets[rets > 0]
        losses = rets[rets <= 0]
        avg_win = float(wins.mean()) if not wins.empty else 0.0
        avg_loss = float(losses.mean()) if not losses.empty else 0.0
        payoff = round(avg_win / abs(avg_loss), 2) if avg_loss < 0 else (float("inf") if avg_win > 0 else 0.0)
        gross_win = float(wins.sum())
        gross_loss = abs(float(rets[rets < 0].sum()))
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)

        row = {col: val for col, val in zip(group_cols, keys)}
        row.update(
            {
                "trades": int(len(grp)),
                "win_rate_pct": round(float((rets > 0).mean() * 100.0), 1),
                "avg_win_pct": round(avg_win, 2),
                "avg_loss_pct": round(avg_loss, 2),
                "payoff_ratio": payoff,
                "avg_return_pct": round(float(rets.mean()), 2),
                "median_return_pct": round(float(rets.median()), 2),
                "avg_mfe_pct": round(float(grp["mfe_pct"].mean()), 2),
                "avg_mae_pct": round(float(grp["mae_pct"].mean()), 2),
                "profit_factor": pf,
                "avg_hold_days": round(float(grp["holding_hours"].mean() / 24.0), 1),
            }
        )
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["profit_factor", "avg_return_pct"], ascending=[False, False]).reset_index(drop=True)
    return out


def _render_meme_rockets_archive(cfg: AppConfig) -> None:
    st.subheader("🚀 Historical Meme Rockets Archive (>= +100% in 15 Trading Days)")
    st.caption(
        "Clean tradable multi-day +100% to +2,500% spikes over the last 2 years "
        "(reverse-split and zero-volume Yahoo glitches filtered out via >= 500k shares & >= $2M peak volume)."
    )

    rockets = load_meme_rockets(cfg)
    if rockets.empty:
        if st.button("🚀 Build Historical Meme Rockets Catalog Now"):
            with st.spinner("Scanning curated daily bars for clean >= +100% rockets..."):
                build_meme_rockets_catalog(cfg)
            st.rerun()
        st.info("No historical meme rockets catalog found yet. Click the button above (or run `python -m platform_core.meme_rockets`).")
        return

    f1, f2, f3, f4 = st.columns([1.8, 1.3, 1.3, 1.3])
    q = f1.text_input("Search ticker or name", placeholder="e.g. ROLR, BNAI, BYND...", key="mr_q").strip().lower()
    mkts = sorted(rockets["market"].dropna().unique().tolist())
    sel_mkts = f2.multiselect("Market", mkts, default=mkts, key="mr_mkt")
    min_gain = f3.selectbox("Min 15d Gain", [100, 200, 300, 500, 1000], index=0, format_func=lambda g: f">= +{g}%", key="mr_gain")
    min_short = f4.selectbox("Min Short %", [0, 10, 20], index=0, format_func=lambda s: "All" if s == 0 else f">= {s}%", key="mr_short")

    sub = rockets[
        rockets["market"].isin(sel_mkts)
        & (rockets["peak_15d_gain_pct"] >= float(min_gain))
    ].copy()
    if min_short > 0:
        sub = sub[sub["short_percent_of_float"].fillna(0.0) * 100.0 >= float(min_short)]
    if q:
        mask = sub["ticker"].str.lower().str.contains(q, na=False) | sub["name"].str.lower().str.contains(q, na=False)
        sub = sub[mask]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clean Rockets Found", f"{len(sub):,}")
    m2.metric("Median 15d Peak", f"+{sub['peak_15d_gain_pct'].median():.0f}%" if not sub.empty else "—")
    m3.metric("Biggest 15d Run", f"+{sub['peak_15d_gain_pct'].max():.0f}%" if not sub.empty else "—")
    m4.metric("Micro-Cap Share", f"{(sub['market_cap_tier'] == 'micro').mean() * 100:.0f}%" if not sub.empty else "—")

    if sub.empty:
        st.info("No historical rockets match these filters.")
        return

    shown = sub.head(300).reset_index(drop=True)
    shown["mc_fmt"] = shown["market_cap"].map(format_market_cap)
    shown["float_fmt"] = shown["float_shares"].map(format_market_cap)
    shown["short_pct_disp"] = (shown["short_percent_of_float"] * 100.0).round(1)
    shown["yahoo_url"] = shown["ticker"].map(yahoo_finance_url)

    cols = [
        "ticker", "name", "market", "peak_date", "start_price", "peak_price",
        "peak_15d_gain_pct", "peak_rvol", "mc_fmt", "float_fmt", "short_pct_disp", "yahoo_url",
    ]
    ev = st.dataframe(
        shown[cols],
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", width="small"),
            "name": st.column_config.TextColumn("Company"),
            "market": st.column_config.TextColumn("Market", width="small"),
            "peak_date": st.column_config.DateColumn("Peak Date"),
            "start_price": st.column_config.NumberColumn("Start", format="%.2f"),
            "peak_price": st.column_config.NumberColumn("Peak", format="%.2f"),
            "peak_15d_gain_pct": st.column_config.NumberColumn("15d Gain %", format="+%.0f%%"),
            "peak_rvol": st.column_config.NumberColumn("Peak RVOL", format="%.1fx"),
            "mc_fmt": st.column_config.TextColumn("Mkt Cap", width="small"),
            "float_fmt": st.column_config.TextColumn("Float", width="small"),
            "short_pct_disp": st.column_config.NumberColumn("Short %", format="%.1f%%"),
            "yahoo_url": st.column_config.LinkColumn("Yahoo", display_text="Open ↗"),
        },
    )

    sel_rows = ev.selection.rows if ev and hasattr(ev, "selection") else []
    tickers_list = shown["ticker"].tolist()
    label_map = {
        r["ticker"]: f"{r['ticker']} (+{r['peak_15d_gain_pct']:.0f}% on {str(r['peak_date'])[:10]})"
        for _, r in shown.iterrows()
    }
    def_idx = sel_rows[0] if sel_rows else 0
    b1, b2, b3 = st.columns([2.4, 1.5, 1.3])
    picked = b1.selectbox(
        "Inspect rocket",
        options=tickers_list,
        index=def_idx,
        label_visibility="collapsed",
        format_func=lambda t: label_map.get(t, t),
    )
    if b2.button("🧭 Open Chart in Explorer", type="primary"):
        st.session_state["explorer_detail_ticker"] = picked
        st.session_state["explorer_show_detail"] = True
        st.session_state["navigate_to"] = "explorer"
        st.rerun()
    with b3:
        render_yahoo_finance_button(picked, label="🔗 Yahoo Finance")


def render(cfg: AppConfig) -> None:
    st.title("After-Action Reports")
    st.caption(
        "Automatic hypothetical exit outcomes for completed signals, including win rate vs. average return, "
        "payoff ratio, MFE/MAE, exit rationale, cohort breakdowns, and Historical Meme Rockets."
    )

    page_mode = st.radio(
        "View",
        ["📊 Strategy After-Action Reports", "🚀 Historical Meme Rockets Archive (>= +100%)"],
        horizontal=True,
        label_visibility="collapsed",
        key="aa_page_mode",
    )
    if page_mode.startswith("🚀"):
        _render_meme_rockets_archive(cfg)
        return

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

    # Join market, cap tier, market cap, and 20d median dollar volume for cohort filtering
    summary = load_ticker_table(cfg)
    join_cols = [c for c in ("ticker", "market", "market_cap_tier", "market_cap", "median_dollar_vol_20d") if c in summary.columns]
    if not summary.empty and "ticker" in join_cols:
        reports = reports.merge(
            summary[join_cols].drop_duplicates("ticker"),
            on="ticker",
            how="left",
        )
    for col, default_val in [("market", "unknown"), ("market_cap_tier", "unknown")]:
        if col not in reports.columns:
            reports[col] = default_val
        else:
            reports[col] = reports[col].fillna(default_val)
    if "market_cap" not in reports.columns:
        reports["market_cap"] = float("nan")
    if "median_dollar_vol_20d" not in reports.columns:
        reports["median_dollar_vol_20d"] = float("nan")

    def _dvol_bucket(v):
        if pd.isna(v):
            return "0_unknown"
        f = float(v)
        if f < 1e6:
            return "1_low (<1M/d)"
        if f < 5e6:
            return "2_med (1M-5M/d)"
        if f < 25e6:
            return "3_high (5M-25M/d)"
        return "4_very_high (25M+/d)"

    def _cap_bucket(v):
        if pd.isna(v):
            return "0_unknown"
        f = float(v)
        if f < 300e6:
            return "1_micro (<300M)"
        if f < 1e9:
            return "2_small_lo (300M-1B)"
        if f < 2e9:
            return "3_small_hi (1B-2B)"
        if f < 5e9:
            return "4_mid_lo (2B-5B)"
        return "5_mid_hi (5B-10B)"

    reports["dvol_bucket"] = reports["median_dollar_vol_20d"].map(_dvol_bucket)
    reports["cap_bucket"] = reports["market_cap"].map(_cap_bucket)

    rockets_df = load_meme_rockets(cfg)
    rocket_tickers = set(rockets_df["ticker"].tolist()) if not rockets_df.empty else set()
    reports["tag"] = [
        "🚀 MEME IGNITION"
        if sid == "meme_ignition_breakout"
        else ("🚀 Meme Rocket" if tk in rocket_tickers else "Swing")
        for sid, tk in zip(reports["strategy_id"], reports["ticker"])
    ]

    # Compute per-strategy profit factor on unfiltered data to unselect weak strategies by default
    all_strats = sorted(reports["strategy_id"].unique().tolist())
    strat_pf = {}
    for s, grp in reports.groupby("strategy_id"):
        r = grp["return_pct"].astype(float)
        gl = abs(float(r[r < 0].sum()))
        gw = float(r[r > 0].sum())
        strat_pf[s] = (gw / gl) if gl > 0 else float("inf")
    # Default: keep stronger strategy(ies) (PF >= 0.92, plus meme_ignition_breakout if present) and exclude 'low' rank
    default_strats = [s for s in all_strats if strat_pf.get(s, 0.0) >= 0.92 or s == "meme_ignition_breakout"]
    if not default_strats and all_strats:
        best_s = max(all_strats, key=lambda s: strat_pf.get(s, 0.0))
        default_strats = [best_s]

    all_ranks = [r for r in ("strong", "medium", "low") if r in set(reports["rank"])]
    default_ranks = [r for r in ("strong", "medium") if r in all_ranks] or all_ranks
    all_markets = sorted(reports["market"].unique().tolist())
    all_tiers = [t for t in ("mid", "small", "micro", "unknown") if t in set(reports["market_cap_tier"])]
    # Include micro by default if meme_ignition_breakout is active so Meme Ignition trades aren't hidden
    default_tiers = (
        [t for t in ("mid", "small", "micro") if t in all_tiers]
        if "meme_ignition_breakout" in default_strats
        else ([t for t in ("mid", "small") if t in all_tiers] or all_tiers)
    )
    all_reasons = sorted(reports["exit_reason"].unique().tolist())

    # Filters (2 clean rows)
    f1, f2, f3 = st.columns([1.2, 2.2, 1.4])
    scope = f1.selectbox("Source", ["All", "Live Only", "Historical Prefill Only"])
    sel_strats = f2.multiselect("Strategy", all_strats, default=default_strats, format_func=strategy_label)
    sel_ranks = f3.multiselect("Rank", all_ranks, default=default_ranks)

    f4, f5, f6, f7 = st.columns([1.3, 1.3, 1.3, 1.7])
    sel_markets = f4.multiselect("Market", all_markets, default=all_markets)
    sel_tiers = f5.multiselect("Cap Tier", all_tiers, default=default_tiers)
    min_dvol_label = f6.selectbox("Min 20d $ Vol", ["All", ">= 1M/d", ">= 5M/d", ">= 25M/d"], index=0)
    min_dvol_map = {"All": 0.0, ">= 1M/d": 1e6, ">= 5M/d": 5e6, ">= 25M/d": 25e6}
    min_dvol = min_dvol_map[min_dvol_label]
    sel_reasons = f7.multiselect("Exit Reason", all_reasons, default=all_reasons, format_func=exit_reason_label)

    unselected_notes = []
    excluded_strats = [strategy_label(s) for s in all_strats if s not in default_strats]
    if excluded_strats:
        unselected_notes.append(f"weaker strategy ({', '.join(excluded_strats)})")
    if "low" in all_ranks and "low" not in default_ranks:
        unselected_notes.append("`low` rank")
    if "micro" in all_tiers and "micro" not in default_tiers:
        unselected_notes.append("`micro` cap tier")
    if unselected_notes:
        st.caption(
            f"Default view excludes {', '.join(unselected_notes)} (negative historical expectancy) — "
            "re-select any of them above to inspect full unfiltered results."
        )

    df = reports[
        reports["strategy_id"].isin(sel_strats)
        & reports["rank"].isin(sel_ranks)
        & reports["market"].isin(sel_markets)
        & reports["market_cap_tier"].isin(sel_tiers)
        & reports["exit_reason"].isin(sel_reasons)
    ]
    if scope == "Live Only":
        df = df[~df["is_historical_prefill"]]
    elif scope == "Historical Prefill Only":
        df = df[df["is_historical_prefill"]]
    if min_dvol > 0:
        df = df[df["median_dollar_vol_20d"].fillna(0.0) >= min_dvol]

    if df.empty:
        st.warning("No reports match the selected filters.")
        return

    df = df.copy()
    df["Strategy"] = df["strategy_id"].map(strategy_label)
    df["Trigger"] = df["trigger_type"].map(trigger_label)
    df["Exit"] = df["exit_reason"].map(exit_reason_label)

    # KPI cards (including Win Rate vs Avg Win/Loss & Expectancy)
    rets = df["return_pct"].astype(float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    win_rate = float((rets > 0).mean() * 100.0)
    avg_win = float(wins.mean()) if not wins.empty else 0.0
    avg_loss = float(losses.mean()) if not losses.empty else 0.0
    payoff = avg_win / abs(avg_loss) if avg_loss < 0 else float("inf")
    gross_win = float(wins.sum())
    gross_loss = abs(float(rets[rets < 0].sum()))
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Closed Signals", f"{len(df):,}")
    k2.metric("Win Rate", f"{win_rate:.1f}%", f"Avg Win {avg_win:+.1f}%", delta_color="off")
    k3.metric("Avg Return", f"{rets.mean():+.2f}%", f"Avg Loss {avg_loss:+.1f}%", delta_color="off")
    k4.metric("Payoff Ratio", f"{payoff:.2f}x" if payoff != float("inf") else "∞")
    k5.metric("Avg MFE", f"{df['mfe_pct'].mean():+.1f}%", f"MAE {df['mae_pct'].mean():+.1f}%", delta_color="off")
    k6.metric("Profit Factor", f"{pf:.2f}" if pf != float("inf") else "∞")

    # Cohort breakdowns (respects current filters; includes Cap Bucket & Dollar Volume Bucket)
    st.subheader("Performance Breakdown")
    bd_view = st.radio(
        "Breakdown Dimension",
        [
            "Strategy × Rank × Trigger",
            "Strategy × Market Cap Bucket",
            "Strategy × 20d Dollar Volume",
            "Strategy × Market × Cap Tier",
            "Strategy × Exit Reason",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="aa_breakdown",
    )
    if bd_view == "Strategy × Rank × Trigger":
        st.dataframe(_build_cohort_table(df, ["Strategy", "rank", "Trigger"]), use_container_width=True, hide_index=True)
    elif bd_view == "Strategy × Market Cap Bucket":
        st.dataframe(_build_cohort_table(df, ["Strategy", "cap_bucket"]), use_container_width=True, hide_index=True)
    elif bd_view == "Strategy × 20d Dollar Volume":
        st.dataframe(_build_cohort_table(df, ["Strategy", "dvol_bucket"]), use_container_width=True, hide_index=True)
    elif bd_view == "Strategy × Market × Cap Tier":
        st.dataframe(_build_cohort_table(df, ["Strategy", "market", "market_cap_tier"]), use_container_width=True, hide_index=True)
    else:
        st.dataframe(_build_cohort_table(df, ["Strategy", "Exit"]), use_container_width=True, hide_index=True)

    # Full table (capped to most recent 500 rows for fast browser rendering)
    st.subheader("Completed Signals")
    display_cols = [
        "tag",
        "ticker",
        "market",
        "market_cap_tier",
        "Strategy",
        "strategy_version",
        "rank",
        "Trigger",
        "triggered_at",
        "entry_price",
        "exit_at",
        "exit_price",
        "Exit",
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
            f"{r['ticker']} | {r['Strategy']} | {str(r['triggered_at'])[:10]} | "
            f"{float(r['return_pct']):+.2f}% ({r['Exit']})"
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
                f"{r['ticker']} | {r['Strategy']} | {str(r['triggered_at'])[:10]} | "
                f"{float(r['return_pct']):+.2f}% ({r['Exit']})"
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
