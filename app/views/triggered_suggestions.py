"""Page 1: Triggered Suggestions (Actionable Landing Page — triggered signals ONLY)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.data_access import load_recent_poll_runs, load_triggered_signals
from app.ui_components import (
    parse_json_safe,
    rank_label,
    render_ai_research_panel,
    render_yahoo_finance_button,
    strategy_label,
    trigger_label,
)
from platform_core.config import AppConfig
from platform_core.engine import run_daily_scan
from platform_core.ingest import run_incremental_ingest
from platform_core.live_poll import run_intraday_poll


def render(cfg: AppConfig) -> None:
    st.title("Triggered Suggestions")
    st.caption(
        "Actionable opportunities ONLY — stocks shown here passed Stage 2 setup detection "
        "and subsequently fired a valid pullback or breakout trigger."
    )

    # Top operational bar
    runs = load_recent_poll_runs(cfg, limit=5)
    last_run_str = "Never"
    if not runs.empty:
        r0 = runs.iloc[0]
        last_run_str = f"{r0['kind']} at {str(r0['started_at'])[:16]} UTC ({r0['status']})"

    op1, op2, op3 = st.columns([3, 1.3, 1.3])
    op1.info(f"**Last engine check:** {last_run_str}")
    if op2.button("⚡ Poll Active Setups", help="Check live 5m Yahoo bars for active Stage 2 setups only"):
        with st.spinner("Polling active latent setups..."):
            stats = run_intraday_poll(cfg)
        st.success(
            f"Polled {stats.setups_checked} setup(s): "
            f"{stats.new_triggers} new trigger(s), {stats.invalidated} invalidated."
        )
        st.rerun()
    if op3.button("🔄 Run Daily Scan", help="Run incremental ingest + daily two-stage scan"):
        with st.spinner("Running incremental ingest & daily scan..."):
            run_incremental_ingest(cfg)
            stats = run_daily_scan(cfg)
        st.success(
            f"Checked {stats.tickers_checked} tickers: "
            f"{stats.new_setups} setup(s), {stats.new_triggers} trigger(s), {stats.exits_closed} closed."
        )
        st.rerun()

    # Filters
    f1, f2, f3, f4, f5 = st.columns([1.0, 1.4, 1.2, 1.1, 1.2])
    status_choice = f1.selectbox("Status", ["open", "all", "closed"], index=0)
    signals = load_triggered_signals(cfg, status=None if status_choice == "all" else status_choice)

    if signals.empty:
        st.warning(
            "No triggered signals match the current filter. "
            "Run `python -m platform_core.engine` (or click **Run Daily Scan** above) to scan your dataset."
        )
        return

    # Attach median_dollar_vol_20d from fast cached ticker summary when available
    from app.data_access import load_ticker_table

    summary = load_ticker_table(cfg)
    if not summary.empty and "median_dollar_vol_20d" in summary.columns:
        signals = signals.merge(
            summary[["ticker", "median_dollar_vol_20d"]].drop_duplicates("ticker"),
            on="ticker",
            how="left",
        )
    else:
        signals["median_dollar_vol_20d"] = float("nan")

    all_strats = sorted(signals["strategy_id"].dropna().unique().tolist())
    all_markets = sorted(signals["market"].dropna().unique().tolist()) if "market" in signals.columns else []
    all_types = sorted(signals["trigger_type"].dropna().unique().tolist())

    sel_strats = f2.multiselect("Strategy", all_strats, default=all_strats, format_func=strategy_label)
    sel_markets = f3.multiselect("Market", all_markets, default=all_markets) if all_markets else []
    sel_types = f4.multiselect("Trigger Type", all_types, default=all_types, format_func=trigger_label)
    min_dvol_label = f5.selectbox(
        "Min 20d $ Vol",
        ["All", ">= 1M/d", ">= 5M/d", ">= 25M/d"],
        index=0,
    )
    min_dvol_map = {"All": 0.0, ">= 1M/d": 1e6, ">= 5M/d": 5e6, ">= 25M/d": 25e6}
    min_dvol = min_dvol_map[min_dvol_label]

    filtered = signals[
        signals["strategy_id"].isin(sel_strats)
        & signals["trigger_type"].isin(sel_types)
    ]
    if all_markets and sel_markets:
        filtered = filtered[filtered["market"].isin(sel_markets)]
    if min_dvol > 0:
        filtered = filtered[filtered["median_dollar_vol_20d"].fillna(0.0) >= min_dvol]

    # Summary metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Triggered Signals", len(filtered))
    m2.metric("🟢 Strong", int((filtered["rank"] == "strong").sum()))
    m3.metric("🟡 Medium", int((filtered["rank"] == "medium").sum()))
    m4.metric("⚪ Low", int((filtered["rank"] == "low").sum()))

    st.divider()

    # Grouped by Strong / Medium / Low
    for rank_key in ("strong", "medium", "low"):
        bucket = filtered[filtered["rank"] == rank_key]
        if bucket.empty:
            continue
        st.subheader(f"{rank_label(rank_key)} ({len(bucket)})")
        for _, row in bucket.iterrows():
            sig = row.to_dict()
            plan = parse_json_safe(sig.get("exit_plan_json"))
            ccy = sig.get("currency") or ""
            tier = sig.get("market_cap_tier") or "unknown"
            short_pct = sig.get("short_percent_of_float")
            short_str = f" · Short {float(short_pct):.0%}" if pd.notna(short_pct) else ""

            is_meme = sig["strategy_id"] == "meme_ignition_breakout"
            meme_badge = "  `🚀 MEME IGNITION · High-Risk / Small Size`" if is_meme else ""

            with st.container(border=True):
                h1, h2, h3 = st.columns([2.6, 1.4, 1.4])
                h1.markdown(
                    f"### {sig['ticker']} — {sig.get('name') or sig['ticker']}{meme_badge}  \n"
                    f"**{strategy_label(sig['strategy_id'])}** (v{sig['strategy_version']}) · "
                    f"`{trigger_label(sig['trigger_type'])}` · "
                    f"{sig.get('market', '')} · {tier}-cap{short_str}"
                )
                h2.metric(
                    "Entry Price",
                    f"{float(sig['entry_price']):.2f} {ccy}".strip(),
                    delta=f"Score {float(sig['score']):.0f}/100",
                )
                h3.markdown(
                    f"**Triggered:** `{str(sig['triggered_at'])[:16]}`  \n"
                    f"**Source:** `{sig['trigger_source']}`  \n"
                    f"**Status:** `{sig['status']}`"
                )

                st.markdown(f"**Trigger Rationale:** {sig.get('trigger_rationale') or '—'}")
                st.markdown(f"**Setup Context:** {sig.get('setup_rationale') or '—'}")

                if plan:
                    parts = [f"Init Stop: `{plan.get('initial_stop_price')}`"]
                    tiers = plan.get("scale_out_tiers") or []
                    if tiers:
                        t_str = ", ".join(
                            f"+{float(t['target_pct']):.0%} ({float(t['fraction']):.0%} @ {t['target_price']})"
                            for t in tiers
                        )
                        parts.append(f"Scale-Out: `{t_str}`")
                    elif float(plan.get("scale_out_fraction", 0.0) or 0.0) > 0:
                        parts.append(
                            f"Scale-Out (+{float(plan.get('scale_out_target_pct', 0.10)):.0%}): `{plan.get('scale_out_target_price')}`"
                        )
                    mom = str(plan.get("momentum_fail_indicator", "none"))
                    if mom.lower() not in {"none", "off", ""}:
                        parts.append(f"Momentum Fail: `{mom}`")
                    parts.append(f"Max Hold: `{plan.get('max_holding_trading_days')}d`")
                    st.caption("Exit Plan — " + " | ".join(parts))

                a1, a2, a3, _ = st.columns([1.3, 1.4, 1.5, 2.2])
                if a1.button("🔍 Inspect Signal", key=f"inspect_{sig['signal_id']}"):
                    st.session_state["selected_signal_id"] = sig["signal_id"]
                    st.session_state["navigate_to"] = "signal_detail"
                    st.rerun()
                with a2:
                    render_yahoo_finance_button(sig["ticker"])
                ai_open_id = st.session_state.get("sugg_ai_open_id")
                is_ai_open = ai_open_id == sig["signal_id"]
                if a3.button(
                    "✖ Close AI Research" if is_ai_open else "🤖 AI Research",
                    key=f"toggle_ai_{sig['signal_id']}",
                ):
                    st.session_state["sugg_ai_open_id"] = None if is_ai_open else sig["signal_id"]
                    st.rerun()

                if is_ai_open:
                    with st.container(border=True):
                        render_ai_research_panel(
                            ticker=sig["ticker"],
                            cfg=cfg,
                            signal_id=sig["signal_id"],
                            key_prefix=f"sugg_{sig['signal_id']}",
                        )
