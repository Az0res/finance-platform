"""Page 2: Signal Detail (Derek Banas Plotly Chart + Rationales + Exit Plan + AI Research)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.charts import PLOTLY_CONFIG, build_price_chart
from app.data_access import (
    load_after_action_reports,
    load_sentiment_history,
    load_ticker_daily_indicators,
    load_ticker_intraday_5m,
    load_triggered_signals,
)
from app.ui_components import (
    exit_reason_label,
    parse_json_safe,
    rank_label,
    render_ai_research_panel,
    render_notebook_download_button,
    render_yahoo_finance_button,
    strategy_label,
    trigger_label,
)
from platform_core.config import AppConfig


def render(cfg: AppConfig) -> None:
    st.title("Signal Detail")

    signals = load_triggered_signals(cfg, status=None)
    if signals.empty:
        st.info("No triggered signals exist yet.")
        return

    options = signals["signal_id"].tolist()
    labels = {
        r["signal_id"]: (
            f"{r['ticker']} | {strategy_label(r['strategy_id'])} | "
            f"{r['rank'].upper()} ({r['score']:.0f}) | {str(r['triggered_at'])[:10]} ({r['status']})"
        )
        for _, r in signals.iterrows()
    }

    default_id = st.session_state.get("selected_signal_id")
    default_idx = options.index(default_id) if default_id in options else 0

    sel_id = st.selectbox(
        "Select Triggered Signal",
        options=options,
        index=default_idx,
        format_func=lambda sid: labels.get(sid, sid),
    )
    st.session_state["selected_signal_id"] = sel_id
    sig = signals[signals["signal_id"] == sel_id].iloc[0].to_dict()
    ticker = sig["ticker"]

    if sig["strategy_id"] == "meme_ignition_breakout":
        st.warning(
            "🚀 **MEME IGNITION (High-Risk / Small-Size Lottery Profile):** "
            "Micro/small-cap volume explosion with wider `-15%` stop cap and high-target scale-outs (+50% / +150%)."
        )

    # Check if an after-action report exists for this signal
    reports = load_after_action_reports(cfg)
    aa_row = None
    if not reports.empty and sel_id in set(reports["signal_id"]):
        aa_row = reports[reports["signal_id"] == sel_id].iloc[0].to_dict()

    # Header KPI strip (compact formatting to avoid truncation on 1280px viewports)
    ccy = sig.get("currency") or ""
    c1, c2, c3, c4, c5 = st.columns([1.0, 1.2, 1.2, 1.1, 1.1])
    c1.metric("Ticker", ticker, sig.get("market") or "")
    c2.metric("Rank", sig["rank"].upper(), f"Score {float(sig['score']):.0f}/100")
    c3.metric("Trigger", trigger_label(sig["trigger_type"]), str(sig["triggered_at"])[:10])
    c4.metric(f"Entry ({ccy})" if ccy else "Entry", f"{float(sig['entry_price']):.2f}")
    if aa_row:
        c5.metric("Return", f"{float(aa_row['return_pct']):+.2f}%", exit_reason_label(aa_row["exit_reason"]))
    else:
        c5.metric("Status", sig["status"].upper(), sig["trigger_source"])

    # Chart controls
    st.subheader("Interactive Technical Chart (Derek Banas Toolkit)")
    t1, t2, t3, t4, t5 = st.columns([1, 1, 1, 1, 1.5])
    show_bb = t1.checkbox("Bollinger Bands", value=True, key="sd_bb")
    show_ichi = t2.checkbox("Ichimoku Cloud", value=True, key="sd_ichi")
    show_ema = t3.checkbox("EMA 10", value=True, key="sd_ema")
    show_chikou = t4.checkbox("Chikou (visual)", value=False, key="sd_chikou")
    lookback = t5.slider("Daily bars shown", min_value=60, max_value=260, value=140, step=20)

    timeframe = st.radio(
        "Timeframe",
        ["Daily Bars", "5-Minute Intraday Bars"],
        horizontal=True,
        label_visibility="collapsed",
        key="sd_tf",
    )
    if timeframe == "Daily Bars":
        ind = load_ticker_daily_indicators(cfg, ticker)
        fig = build_price_chart(
            ind.tail(lookback),
            ticker=ticker,
            show_bollinger=show_bb,
            show_ichimoku=show_ichi,
            show_emas=show_ema,
            show_chikou=show_chikou,
            signal=sig,
            after_action=aa_row,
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

    # Explanations & Exit Plan
    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.markdown("#### Signal Explanation")
            st.markdown(f"**Strategy:** {strategy_label(sig['strategy_id'])} (v{sig['strategy_version']})")
            st.markdown(f"**Setup Detected:** `{str(sig.get('setup_at') or '—')[:16]}`")
            st.markdown(f"**Why Setup Armed:** {sig.get('setup_rationale') or '—'}")
            st.markdown(f"**Why Trigger Fired:** {sig.get('trigger_rationale') or '—'}")
            st.markdown(f"**Rank Breakdown:** {sig.get('rank_rationale') or '—'}")

    with col_r:
        with st.container(border=True):
            st.markdown("#### Exit Plan & Outcome")
            plan = parse_json_safe(sig.get("exit_plan_json"))
            if plan:
                tiers = plan.get("scale_out_tiers") or []
                scale_frac = float(plan.get("scale_out_fraction", 0.0) or 0.0)
                if tiers:
                    tier_lines = ", ".join(
                        f"**+{float(t['target_pct']):.0%}** (`{float(t['fraction']):.0%}` @ `{t['target_price']}`)"
                        for t in tiers
                    )
                    scale_line = f"- **Tiered Scale-Out:** {tier_lines} (then trail runner at `{plan.get('post_scale_trailing_atr_mult')}× ATR`)\n"
                elif scale_frac > 0:
                    scale_line = (
                        f"- **Scale-Out Target:** `{plan.get('scale_out_target_price')}` "
                        f"(`+{float(plan.get('scale_out_target_pct', 0.10)):.0%}`, sell `{scale_frac:.0%}`)\n"
                    )
                else:
                    scale_line = "- **Scale-Out:** Disabled (let winners run on trailing stop)\n"
                mom_ind = str(plan.get("momentum_fail_indicator", "none"))
                mom_line = (
                    f"- **Momentum Failure Guard:** daily close below `{mom_ind}`\n"
                    if mom_ind.lower() not in {"none", "off", ""}
                    else "- **Momentum Failure Guard:** Disabled (avoid early chop-outs)\n"
                )
                cap_pct = float(plan.get("max_stop_loss_pct", 0.0) or 0.0)
                cap_note = f", max `{cap_pct:.0%}` cap" if cap_pct > 0 else ""
                st.markdown(
                    f"- **Initial Trailing Stop:** `{plan.get('initial_stop_price')}` "
                    f"(`{plan.get('trailing_stop_atr_mult')}× ATR`{cap_note})\n"
                    f"{scale_line}"
                    f"{mom_line}"
                    f"- **Max Holding Window:** `{plan.get('max_holding_trading_days')}` trading days"
                )
            if aa_row:
                st.divider()
                st.markdown(
                    f"**Closed:** `{str(aa_row['exit_at'])[:16]}` at `{float(aa_row['exit_price']):.2f}`  \n"
                    f"**Exit Reason:** {exit_reason_label(aa_row['exit_reason'])}  \n"
                    f"**Return:** `{float(aa_row['return_pct']):+.2f}%` | "
                    f"**MFE:** `{float(aa_row['mfe_pct']):+.2f}%` | "
                    f"**MAE:** `{float(aa_row['mae_pct']):+.2f}%` | "
                    f"**Hold:** `{float(aa_row['holding_hours']) / 24.0:.1f}d`"
                )

    # Actions: Yahoo Finance + Notebook + AI Research
    st.divider()
    act1, act2, _ = st.columns([1.4, 1.5, 3])
    with act1:
        render_yahoo_finance_button(ticker)
    with act2:
        render_notebook_download_button(ticker=ticker, signal=sig, key=f"sd_nb_{sel_id}")
    st.subheader(f"Ad-Hoc AI Research & Sentiment — {ticker}")
    render_ai_research_panel(ticker=ticker, cfg=cfg, signal_id=sel_id, key_prefix="sd")

    hist = load_sentiment_history(cfg, ticker=ticker)
    if not hist.empty:
        with st.expander(f"Previous Sentiment Runs for {ticker} ({len(hist)})"):
            for _, h in hist.head(5).iterrows():
                st.markdown(
                    f"**{str(h['created_at'])[:16]}** · `{h['sentiment_label']}` "
                    f"(Hype `{h['hype_score']}/10`, {h['provider']})"
                )
                st.markdown(h["summary_md"] or "")
                st.divider()
