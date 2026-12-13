"""Page 3: After-Action Reports & Strategy KPIs."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.data_access import load_after_action_reports, load_ticker_meta
from platform_core.backfill import run_historical_backfill
from platform_core.config import AppConfig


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


def render(cfg: AppConfig) -> None:
    st.title("After-Action Reports")
    st.caption(
        "Automatic hypothetical exit outcomes for completed signals, including win rate vs. average return, "
        "payoff ratio, MFE/MAE, exit rationale, and cohort breakdowns."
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

    # Join market & cap tier metadata for cohort filtering
    meta = load_ticker_meta(cfg)
    if not meta.empty and {"ticker", "market", "market_cap_tier"} <= set(meta.columns):
        reports = reports.merge(
            meta[["ticker", "market", "market_cap_tier"]].drop_duplicates("ticker"),
            on="ticker",
            how="left",
        )
        reports["market"] = reports["market"].fillna("unknown")
        reports["market_cap_tier"] = reports["market_cap_tier"].fillna("unknown")
    else:
        reports["market"] = "unknown"
        reports["market_cap_tier"] = "unknown"

    # Compute per-strategy profit factor on unfiltered data to unselect weak strategies by default
    all_strats = sorted(reports["strategy_id"].unique().tolist())
    strat_pf = {}
    for s, grp in reports.groupby("strategy_id"):
        r = grp["return_pct"].astype(float)
        gl = abs(float(r[r < 0].sum()))
        gw = float(r[r > 0].sum())
        strat_pf[s] = (gw / gl) if gl > 0 else float("inf")
    # Default: keep stronger strategy(ies) (PF >= 0.92, or top 1 strategy if all < 0.92) and exclude 'low' rank
    default_strats = [s for s in all_strats if strat_pf.get(s, 0.0) >= 0.92]
    if not default_strats and all_strats:
        best_s = max(all_strats, key=lambda s: strat_pf.get(s, 0.0))
        default_strats = [best_s]

    all_ranks = [r for r in ("strong", "medium", "low") if r in set(reports["rank"])]
    default_ranks = [r for r in ("strong", "medium") if r in all_ranks] or all_ranks
    all_markets = sorted(reports["market"].unique().tolist())
    all_tiers = [t for t in ("mid", "small", "micro", "unknown") if t in set(reports["market_cap_tier"])]
    default_tiers = [t for t in ("mid", "small") if t in all_tiers] or all_tiers
    all_reasons = sorted(reports["exit_reason"].unique().tolist())

    # Filters (2 clean rows)
    f1, f2, f3 = st.columns([1.2, 2.0, 1.5])
    scope = f1.selectbox("Source", ["All", "Live Only", "Historical Prefill Only"])
    sel_strats = f2.multiselect("Strategy", all_strats, default=default_strats)
    sel_ranks = f3.multiselect("Rank", all_ranks, default=default_ranks)

    f4, f5, f6 = st.columns([1.5, 1.5, 2.0])
    sel_markets = f4.multiselect("Market", all_markets, default=all_markets)
    sel_tiers = f5.multiselect("Cap Tier", all_tiers, default=default_tiers)
    sel_reasons = f6.multiselect("Exit Reason", all_reasons, default=all_reasons)

    unselected_notes = []
    excluded_strats = [s for s in all_strats if s not in default_strats]
    if excluded_strats:
        unselected_notes.append(f"weaker strategy `{', '.join(excluded_strats)}`")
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

    if df.empty:
        st.warning("No reports match the selected filters.")
        return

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

    # Cohort breakdowns (respects current filters; also lets user compare Exit Reasons & Market/Cap tiers)
    st.subheader("Performance Breakdown")
    bd_view = st.radio(
        "Breakdown Dimension",
        ["Strategy × Rank × Trigger", "Strategy × Market × Cap Tier", "Strategy × Exit Reason"],
        horizontal=True,
        label_visibility="collapsed",
        key="aa_breakdown",
    )
    if bd_view == "Strategy × Rank × Trigger":
        st.dataframe(_build_cohort_table(df, ["strategy_id", "rank", "trigger_type"]), use_container_width=True, hide_index=True)
    elif bd_view == "Strategy × Market × Cap Tier":
        st.dataframe(_build_cohort_table(df, ["strategy_id", "market", "market_cap_tier"]), use_container_width=True, hide_index=True)
    else:
        st.dataframe(_build_cohort_table(df, ["strategy_id", "exit_reason"]), use_container_width=True, hide_index=True)

    # Full table (capped to most recent 500 rows for fast browser rendering)
    st.subheader("Completed Signals")
    display_cols = [
        "ticker",
        "market",
        "market_cap_tier",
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
