"""Page 6: Strategy, Trigger & Indicator Reference Guide with outside references."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from platform_core.config import AppConfig


def render(cfg: AppConfig) -> None:
    st.title("Strategy & Trigger Guide")
    st.caption(
        "How the two-stage signal engine works, why each strategy and trigger type is useful, "
        "how Derek Banas's technical indicators are applied, and curated outside references."
    )

    tab_strats, tab_triggers, tab_indicators, tab_exits, tab_refs = st.tabs(
        [
            "🎯 Strategies & Funnel",
            "⚡ Trigger Types",
            "📐 Indicators & Meme Metrics",
            "🛡️ Ranking & Exit Guards",
            "📚 Outside References",
        ]
    )

    # ------------------------------------------------------------------ Tab 1
    with tab_strats:
        st.subheader("Why a Two-Stage Funnel (Setup → Trigger)?")
        st.markdown(
            """
Most retail scanners dump a noisy list of stocks that look "interesting" — leading to chasing
extended candles or buying dead consolidations that never move. This platform separates the
workflow into two strict stages:

1. **Stage 1 — Universe Filter:** Keeps liquid **micro-, small-, and mid-cap** stocks across US + EU
   (default cap `<= 10B`, normalized `GBp → GBP`), removing mega-caps and illiquid shells.
2. **Stage 2 — Latent Setup (Internal Only):** Detects stocks *arming* for a move (volatility
   compression + accumulation, or a fresh high-volume impulse). These stay hidden in the
   optional **Setup Monitor (Debug)** view.
3. **Stage 3 — Actionable Trigger (Main UI):** Only once an armed setup actually confirms with a
   **Breakout** or **Pullback bounce** (via the daily scan or the 15-minute market-hours poller)
   does it appear in **Triggered Suggestions**.
"""
        )

        st.divider()
        st.subheader("Active v1 Strategies")

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.markdown("### 1. Bollinger Squeeze Breakout (v1.2.1)")
                st.markdown("**Trigger Type:** `BREAKOUT` · **Validity Window:** ~5 trading days")
                st.markdown(
                    """
**Stage 2 (Latent Setup):**
- **US Liquidity & Cap Guard:** For US tickers, requires `market cap >= 300M` and 20-day median dollar volume `>= 5M/day` (EU markets keep standard Stage 1 floors).
- **Bollinger Bandwidth Squeeze:** 60-day bandwidth percentile in the bottom `22%` (tight volatility compression).
- **Accumulation Footprint:** Recent up-day `RVOL >= 2.2x` (or 10-day Up/Down volume ratio `>= 1.65`) without an already-extended blow-off bar.
- **Constructive Ichimoku Context:** Price inside or above the Ichimoku Cloud and holding near/above Kijun-sen.

**Stage 3 (Breakout Trigger):**
- Close breaks above the 15-day squeeze box resistance (`+0.5%`) **and** upper Bollinger Band, closing in the upper half of the bar with confirming volume (`RVOL >= 2.3x` daily, or live intraday breakout momentum).

**Why it's useful:**
Volatility is mean-reverting: unusually tight ranges ("Bollinger Squeezes") frequently precede sharp directional expansions. Pairing compression with abnormal up-day volume helps spot quiet accumulation *before* the crowd notices, especially in lower-float micro/small-caps.
"""
                )
                st.markdown(
                    "References: "
                    "[Bollinger Bands & The Squeeze (BollingerBands.com)](https://www.bollingerbands.com/bollinger-bands) · "
                    "[Bollinger Bands Guide (StockCharts ChartSchool)](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/bollinger-bands)"
                )

        with col2:
            with st.container(border=True):
                st.markdown("### 2. Post-Surge Pullback Bounce (v1.2.1)")
                st.markdown("**Trigger Type:** `PULLBACK` · **Validity Window:** ~4 trading days")
                st.markdown(
                    """
**Stage 2 (Latent Setup):**
- **Quality & Liquidity Guard:** Market cap `>= 500M` or 20-day median dollar volume `>= 1.5M` (avoids illiquid micro-cap gap-down traps).
- **Impulse Surge:** High-conviction ignition bar (`daily gain >= +14%` and `RVOL >= 3.2x`) within the last 1–5 sessions.
- **Structure Intact:** Price remains above `surge_low` and not trapped below both the Ichimoku Cloud and Kijun-sen.

**Stage 3 (Pullback Trigger):**
- Controlled retracement (`>= 3%` off peak) on lighter volume into dynamic support (`EMA 10`, `Tenkan-sen`, `Kijun-sen`, `BB mid`, or a `25%–70%` flag retracement).
- **Bounce Confirmation:** Bullish bar closing in the upper half (`close > open` and `close > prior close`) with renewed volume (`RVOL >= 1.5x`). No artificial upper cap on bounce size so strong runners aren't filtered out.

**Why it's useful:**
Chasing the first vertical meme/momentum spike exposes you to brutal immediate drawdowns. Waiting for a lower-volume pullback and confirmed bounce lets you enter the *second wave* with a clear, tight invalidation level (`surge_low`) and much better reward-to-risk.
"""
                )
                st.markdown(
                    "References: "
                    "[Pullback Trading Overview (Investopedia)](https://www.investopedia.com/terms/p/pullback.asp) · "
                    "[Bull Flags & Pennants (StockCharts ChartSchool)](https://chartschool.stockcharts.com/table-of-contents/chart-analysis/chart-patterns/flag-pennant)"
                )

        col3, col4 = st.columns(2)
        with col3:
            with st.container(border=True):
                st.markdown("### 3. 🚀 Meme Spike Continuation (v1.0) — High-Risk / Small Size")
                st.markdown("**Trigger Type:** `BREAKOUT` · **Validity Window:** ~3 trading days · **Profile:** High-Risk / Small Position Size")
                st.markdown(
                    """
**Dedicated Dormant-Wakeup Universe:**
- Allows `price >= $0.50`, `market cap <= $2B`, and previously dormant stocks (`< $250k/day` beforehand) — requiring real liquidity **on the ignition day itself** (`volume >= 500k` shares and `dollar volume >= $2M`).

**Stage 2 (Latent Setup — Day-1 Ignition):**
- Dormant stock (no `>= +25%` spike in the prior 10 sessions) prints an explosion bar: **`+15%` to `+150%`** gain, **`RVOL >= 8×`**, closing strong in the top `40%` of the bar (`close_pos >= 0.60`, filtering out faded pump wicks).

**Stage 3 (Continuation Trigger — Day 2–3):**
- Fires **only** if price breaks cleanly **above Day 1’s high** on Day 2–3 (checked both daily and live every 15 min by the intraday poller) — filtering out the ~65% of Day-1 spikes that immediately fade on Day 2.

**Dedicated Meme Exit Profile:**
- Uses a wider **`-15%` hard stop cap** (so normal intraday whipsaws don't knock you out immediately) and **high-target scale-outs on the way up**: books `33%` at **`+50%`** (moving stop to breakeven), `33%` at **`+150%`**, and trails the final `34%` runner with `3.0× ATR` up to `15` trading days to capture `+300%–+1,000%` tails.
"""
                )

        with col4:
            with st.container(border=True):
                st.markdown("### 4. Derek Banas AutoReg Forecast (v1.0)")
                st.markdown("**Trigger Type:** `BREAKOUT` · **Validity Window:** ~5 trading days · **Horizon:** ~60-Day Forecast / 30d Max Hold")
                st.markdown(
                    """
**Origin (*Python for Finance 6* — `CEI` +300%):**
- Adapted from Derek Banas's autoregressive 60-day projected-ROI screener (`Python for Finance 6.ipynb`), paired with his explicit caveat to **confirm entries with technical indicators** rather than buying raw regression forecasts blind.

**Stage 2 (Latent Setup):**
- **Quality & Trend Guard:** Market cap `>= 300M` or 20-day dollar volume `>= $2M/day`; price above the **Ichimoku Cloud**, **SMA 20**, and **SMA 50** on a bullish attention bar (`RVOL >= 1.5x`, not already parabolic `<= +14%`).
- **Long-Memory `AutoReg(160)` Forecast:** Fits a scale-invariant 160-trading-day autoregressive model (ridge-stabilized OLS) and forecasts **40 trading days (~60 calendar days)** dynamically. Arms when projected ROI is between **`+25%` and `+250%`**.

**Stage 3 (Confirmation Trigger):**
- Fires on Day 2–5 when price breaks out above 10-day resistance on a green candle (`close_pos >= 0.50`) with `RVOL >= 1.5x` (daily or live 15-min bar).

**Dedicated Trend Exit Profile:**
- Uses a wider **`3.0× ATR` (`10%` max cap)** trailing stop and **`30`-trading-day** holding window so medium-term forecasts aren't shaken out by normal multi-week noise.
"""
                )
                st.markdown(
                    "References: "
                    "[Derek Banas — Python for Finance 6 (YouTube)](https://www.youtube.com/watch?v=-x-9YZCXzeI) · "
                    "[Python4Finance GitHub](https://github.com/derekbanas/Python4Finance) · "
                    "[statsmodels AutoReg Docs](https://www.statsmodels.org/stable/generated/statsmodels.tsa.ar_model.AutoReg.html)"
                )

        st.info(
            "All four strategies implement the shared `BaseStrategy` plugin interface in `platform_core/strategies/`, "
            "and historical clean `>= +100%` runners are also cataloged in **After-Action Reports → 🚀 Historical Meme Rockets Archive** and tagged in **Ticker Explorer**."
        )

    # ------------------------------------------------------------------ Tab 2
    with tab_triggers:
        st.subheader("Breakout vs. Pullback Triggers")
        st.markdown(
            "Every actionable signal fires one of two concrete entry triggers. Understanding their "
            "trade-offs helps you size positions and interpret **After-Action Reports**."
        )

        comp = pd.DataFrame(
            [
                {
                    "Dimension": "Core Idea",
                    "BREAKOUT": "Buy strength as price escapes a compressed range / resistance",
                    "PULLBACK": "Buy a confirmed bounce after a temporary dip inside a fresh impulse",
                },
                {
                    "Dimension": "When It Shines",
                    "BREAKOUT": "Start of a new volatility expansion or short-squeeze ignition",
                    "PULLBACK": "Multi-day meme/momentum runners making a second or third leg higher",
                },
                {
                    "Dimension": "Reward / Risk Profile",
                    "BREAKOUT": "Captures explosive runs that never look back; wider stop if candle is tall",
                    "PULLBACK": "Tighter entry price & cleaner invalidation (`surge_low`), higher R-multiple",
                },
                {
                    "Dimension": "Main Failure Mode",
                    "BREAKOUT": "False breakout / bull trap (reverses back into range)",
                    "PULLBACK": "Dead-cat bounce / failed pump (breaks below support on heavy selling)",
                },
                {
                    "Dimension": "Key Confirmation",
                    "BREAKOUT": "Strong RVOL expansion + close near bar high above resistance",
                    "PULLBACK": "Light volume during the dip, followed by expanding volume on bounce",
                },
            ]
        )
        st.dataframe(comp, use_container_width=True, hide_index=True)

        st.markdown(
            """
**Why we wait for confirmation on both:**
- A **latent breakout setup** can sit sideways for weeks or break *downward*; waiting for the resistance breach + volume confirms buyers actually took control.
- A **latent pullback setup** can keep bleeding straight through support; waiting for the bounce candle avoids catching a falling knife.

Outside reading:
- [Breakout Definition & Volume Confirmation (Investopedia)](https://www.investopedia.com/terms/b/breakout.asp)
- [Pullback vs. Reversal (Investopedia)](https://www.investopedia.com/terms/p/pullback.asp)
"""
        )

    # ------------------------------------------------------------------ Tab 3
    with tab_indicators:
        st.subheader("Core Technical Indicators (Derek Banas `Python4Finance` Toolkit)")

        indicators_info = [
            (
                "Bollinger Bands & Bandwidth Squeeze (20, 2σ)",
                "20-day moving average with upper/lower bands at ±2 standard deviations, plus Bandwidth `(upper - lower) / mid` ranked over 60 days.",
                "Measures relative volatility dynamically. Low bandwidth percentile identifies coiled 'squeezes' before big expansions; `%B` shows whether price is riding the upper band (strong trend) or reverting to the mean.",
                "[BollingerBands.com](https://www.bollingerbands.com/bollinger-bands) · "
                "[StockCharts: Bollinger Bands](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/bollinger-bands)",
            ),
            (
                "Ichimoku Cloud / Ichimoku Kinko Hyo (9, 26, 52)",
                "Five-component trend & support/resistance system: Tenkan-sen (9), Kijun-sen (26), Senkou Span A & B forming the Cloud (Kumo), and Chikou Span (26-bar comparison).",
                "Gives an instant read on trend regime (above/inside/below cloud), dynamic pullback support (Tenkan/Kijun), and momentum failure (closing below Kijun). **Important:** Our engine uses strictly lookahead-free cloud alignment and compares `close[t]` vs `close[t-26]` for Chikou so historical backfills never cheat.",
                "[StockCharts: Ichimoku Clouds](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/ichimoku-clouds) · "
                "[Derek Banas Python4Finance (GitHub)](https://github.com/derekbanas/Python4Finance)",
            ),
            (
                "Relative Volume (RVOL) & Up/Down Volume Ratio",
                "Current volume divided by the prior 20-day average volume (excluding today so spikes don't dilute themselves), plus 10-day ratio of up-day vs. down-day volume.",
                "Volume is the footprint of new attention and institutional/retail inflows. Price breakouts without RVOL frequently fail; abnormal RVOL during a quiet squeeze is a classic pre-pump accumulation clue.",
                "[Investopedia: Relative Volume (RVOL)](https://www.investopedia.com/terms/r/relative-volume.asp)",
            ),
            (
                "Average True Range (ATR 14)",
                "14-day average of true daily price range (including overnight gaps), developed by J. Welles Wilder Jr.",
                "Normalizes stops and pullback tolerance to each stock's natural volatility. A volatile small-cap needs a wider stop than a sleepy mid-cap; ATR trailing stops adapt automatically instead of using a brittle fixed percentage.",
                "[StockCharts: Average True Range (ATR)](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/average-true-range-atr)",
            ),
            (
                "Short % of Float, Float Size & Cap Tier",
                "Collected weekly from Yahoo Finance (`shortPercentOfFloat`, `floatShares`, `marketCap`) and joined into every signal.",
                "Meme and explosive momentum moves are heavily amplified when a tight float (`<= 30M` shares) meets elevated short interest (`>= 15%`), because forced short covering accelerates upward breakouts.",
                "[Investopedia: Short Squeeze](https://www.investopedia.com/terms/s/shortsqueeze.asp)",
            ),
            (
                "MFE, MAE & Rolling Sharpe Ratio",
                "Maximum Favorable Excursion (best open gain during trade), Maximum Adverse Excursion (worst drawdown during trade), and annualized rolling Sharpe.",
                "Shown in After-Action Reports and Desktop KPI notebooks to diagnose *why* a strategy wins or loses — e.g. high MFE with low final return means trailing stops or targets should be tuned.",
                "[Investopedia: Maximum Adverse Excursion (MAE)](https://www.investopedia.com/terms/m/maximum-adverse-excursion-mae.asp) · "
                "[Investopedia: Sharpe Ratio](https://www.investopedia.com/terms/s/sharperatio.asp)",
            ),
        ]

        for name, what, why, links in indicators_info:
            with st.container(border=True):
                st.markdown(f"#### {name}")
                st.markdown(f"**What it is:** {what}")
                st.markdown(f"**Why it's useful here:** {why}")
                st.caption(f"Outside references: {links}")

    # ------------------------------------------------------------------ Tab 4
    with tab_exits:
        st.subheader("Deterministic Ranking Rubric (0–100)")
        st.markdown(
            "Every triggered signal receives a transparent, rule-based score — never a black-box LLM guess — "
            "grouped into **🟢 Strong (`>= 72`)**, **🟡 Medium (`48–71`)**, and **⚪ Low (`< 48`)**:"
        )
        rubric = pd.DataFrame(
            [
                {"Component": "Volume Confirmation (RVOL)", "Max Points": 30, "What Earns Top Points": "RVOL >= 4.0x (30), >= 2.5x (24), >= 1.8x (18)"},
                {"Component": "Ichimoku Alignment", "Max Points": 25, "What Earns Top Points": "Price above cloud (+12), bullish cloud (+5), Tenkan > Kijun (+5), Chikou bullish (+3)"},
                {"Component": "Bollinger Regime", "Max Points": 15, "What Earns Top Points": "Squeeze bandwidth rank <= 30% (+8) + constructive %B trend (+7)"},
                {"Component": "Meme / Small-Cap Fuel", "Max Points": 15, "What Earns Top Points": "Micro/small cap (+6), short float >= 15% (+6), float <= 30M (+3)"},
                {"Component": "Trigger Candle Quality", "Max Points": 15, "What Earns Top Points": "Green close (+6) closing in top 25% of bar range (+9)"},
            ]
        )
        st.dataframe(rubric, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Active Automatic Exit Guards (Live Config)")
        ex = cfg.exits
        sf = float(ex.get("scale_out_fraction", 0.0) or 0.0)
        scale_desc = (
            f"Books `{sf:.0%}` profit at `+{float(ex.get('scale_out_target_pct', 0.10)):.0%}`, then protects breakeven and tightens the remaining stop to `{ex.get('post_scale_trailing_atr_mult', 1.5)}× ATR`."
            if sf > 0
            else "Disabled in v1.2 — empirical 1,638-trade testing showed letting fat-tail momentum winners run on the trailing stop outperforms early partial scale-outs."
        )
        mom_ind = str(ex.get("momentum_fail_indicator", "none"))
        mom_desc = (
            f"After Day 1, exits if daily close falls below `{mom_ind}`."
            if mom_ind.lower() not in {"none", "off", ""}
            else "Disabled in v1.2 — avoids getting chopped out on brief pullbacks inside multi-week runners."
        )
        st.markdown(
            f"""
Once a signal triggers, the exit simulator tracks configurable guards from `config/default.yaml`
(conservatively checking stop-loss before take-profit if both hit on the same bar):

1. **Capped ATR Trailing Stop:** Starts at `max(entry - {ex.get('trailing_stop_atr_mult', 2.5)}× ATR, entry × (1 - {float(ex.get('max_stop_loss_pct', 0.06)):.0%}))` and ratchets upward with every new high (hard `{float(ex.get('max_stop_loss_pct', 0.06)):.0%}` stop cap prevents wide-ATR stocks from taking `-12%` to `-16%` hits).
2. **Tiered Scale-Out:** {scale_desc}
3. **Momentum-Failure Guard:** {mom_desc}
4. **Max Holding Window:** Time-exits after `{ex.get('max_holding_trading_days', 15)}` trading days so trends have room to develop without stalling capital indefinitely.
"""
        )

    # ------------------------------------------------------------------ Tab 5
    with tab_refs:
        st.subheader("Curated Outside References")
        st.markdown(
            """
#### Python & Technical Analysis Toolkit
- **[Derek Banas — Python4Finance (GitHub)](https://github.com/derekbanas/Python4Finance)** — Companion notebooks for Derek Banas's Python for Finance YouTube series (Bollinger Bands, Ichimoku Cloud, Plotly candlesticks, daily/cumulative returns, Sharpe ratio).

#### Technical Indicators & Chart Patterns
- **[BollingerBands.com — Official Bollinger Bands & Squeeze Guide](https://www.bollingerbands.com/bollinger-bands)** — John Bollinger's primary reference on Bands, `%B`, Bandwidth, and volatility squeezes.
- **[StockCharts ChartSchool — Bollinger Bands](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/bollinger-bands)** — Formulas, squeeze mechanics, and band-walk behavior.
- **[StockCharts ChartSchool — Ichimoku Clouds](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/ichimoku-clouds)** — Complete breakdown of Tenkan-sen, Kijun-sen, Kumo cloud, and Chikou Span.
- **[StockCharts ChartSchool — Average True Range (ATR)](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/average-true-range-atr)** — Volatility-adjusted trailing stop and range sizing methodology.
- **[StockCharts ChartSchool — Flags & Pennants](https://chartschool.stockcharts.com/table-of-contents/chart-analysis/chart-patterns/flag-pennant)** — Post-impulse consolidation and pullback continuation mechanics.

#### Momentum, Volume, Short Squeezes & Trade Evaluation
- **[Investopedia — Relative Volume (RVOL)](https://www.investopedia.com/terms/r/relative-volume.asp)** — Using abnormal volume to detect catalysts and confirm breakouts.
- **[Investopedia — Breakout Trading](https://www.investopedia.com/terms/b/breakout.asp)** — Resistance breaches, volume confirmation, and avoiding false breakouts.
- **[Investopedia — Pullback Trading](https://www.investopedia.com/terms/p/pullback.asp)** — Distinguishing healthy pullbacks from trend reversals.
- **[Investopedia — Short Squeeze Dynamics](https://www.investopedia.com/terms/s/shortsqueeze.asp)** — Why high short interest + tight float fuel rapid momentum moves (and sharp reversals).
- **[Investopedia — Maximum Adverse Excursion (MAE)](https://www.investopedia.com/terms/m/maximum-adverse-excursion-mae.asp)** — Using MAE/MFE statistics in After-Action Reports to refine stop placement and profit targets.
- **[Investopedia — Sharpe Ratio](https://www.investopedia.com/terms/s/sharperatio.asp)** — Risk-adjusted return evaluation.
"""
        )
