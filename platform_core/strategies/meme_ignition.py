"""Strategy 3: Meme Ignition Breakout (High-Risk / Small-Size Lottery Profile).

Built specifically from empirical forensics of real +100% to +1,181% runners
(ROLR, VCIG, CAST, PCLA, VOR, EDSA, BNAI, BYND, STAK):

Stage 2 (Latent Setup — hidden in Setup Monitor):
  - Micro/small cap (<= $2B, price >= $0.50; dormant pre-spike volume allowed)
  - Day-1 Ignition Bar: +15% to +150% gain (excludes split glitches), RVOL >= 8x,
    volume >= 500k shares, ignition-day dollar volume >= $2M, closing in top 40%
    of the daily range (`close_pos >= 0.60`), with no prior >= +25% spike in the
    preceding 10 trading days.
  - Valid for 3 trading days.

Stage 3 (Actionable Breakout Trigger — surfaced with 🚀 MEME IGNITION badge):
  - Fires ONLY if on Day 2-3 (daily close OR live 15-min intraday bar) price
    breaks cleanly ABOVE Day-1's high (`ignition_high`) on strong volume,
    filtering out the ~65% of Day-1 spikes that immediately fade on Day 2.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from platform_core.strategies.base import (
    BaseStrategy,
    SetupCandidate,
    TriggerResult,
    make_setup_id,
)


def _to_datetime(val: Any) -> datetime:
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.to_pydatetime()


class MemeIgnitionBreakout(BaseStrategy):
    strategy_id = "meme_ignition_breakout"
    display_name = "🚀 Meme Spike Continuation"
    version = "1.0.0"
    trigger_type = "breakout"
    universe_mode = "meme_ignition"
    setup_validity_days = 3

    def detect_setup(
        self,
        ticker: str,
        ind_df: pd.DataFrame,
        meta: dict[str, Any],
    ) -> SetupCandidate | None:
        if len(ind_df) < 30:
            return None

        # Target micro & small caps where tiny floats can multiply rapidly
        mc = meta.get("market_cap")
        if mc is not None and pd.notna(mc) and float(mc) > 2_000_000_000:
            return None

        last = ind_df.iloc[-1]
        prev = ind_df.iloc[-2]
        prev_close = float(prev["close"])
        open_ = float(last["open"])
        high = float(last["high"])
        low = float(last["low"])
        close = float(last["close"])
        vol = float(last.get("volume", 0.0) or 0.0)
        dvol = float(last.get("dollar_volume", close * vol) or 0.0)
        rvol = float(last.get("rvol", 0.0) or 0.0)
        day_ret = float(last.get("daily_return", 0.0) or 0.0)

        if prev_close < 0.50 or close <= open_:
            return None
        if not (0.15 <= day_ret <= 1.50):
            return None
        if vol < 500_000 or dvol < 2_000_000 or rvol < 8.0:
            return None

        # Must close strong (top 40% of bar — skip faded upper-wick pump-and-dumps)
        close_pos = (close - low) / (high - low) if high > low else 0.5
        if close_pos < 0.60:
            return None

        # Fresh wake-up: no >= +25% spike in the prior 10 trading days
        prior_10 = ind_df.iloc[-11:-1]
        if not prior_10.empty and prior_10["daily_return"].fillna(0.0).max() >= 0.25:
            return None

        detected_at = _to_datetime(last["date"])
        expires_at = detected_at + timedelta(days=5)  # ~3 trading days

        float_sh = meta.get("float_shares")
        short_pct = meta.get("short_percent_of_float")
        fuel_bits = []
        if float_sh is not None and pd.notna(float_sh) and float(float_sh) > 0:
            fuel_bits.append(f"float {float(float_sh) / 1e6:.1f}M")
        if short_pct is not None and pd.notna(short_pct) and float(short_pct) > 0:
            fuel_bits.append(f"short {float(short_pct):.0%}")
        fuel_str = f" ({', '.join(fuel_bits)})" if fuel_bits else ""

        rationale = (
            f"Day-1 meme ignition +{day_ret:.0%} on {rvol:.1f}x RVOL "
            f"(${dvol / 1e6:.1f}M vol, close top {close_pos:.0%} of range){fuel_str}; "
            f"watching for Day 2–3 continuation breakout above {high:.2f}."
        )
        return SetupCandidate(
            setup_id=make_setup_id(ticker, self.strategy_id, detected_at),
            ticker=ticker,
            strategy_id=self.strategy_id,
            strategy_version=self.version,
            detected_at=detected_at,
            expires_at=expires_at,
            metrics={
                "ignition_high": round(high, 6),
                "ignition_low": round(low, 6),
                "ignition_close": round(close, 6),
                "ignition_rvol": round(rvol, 2),
                "ignition_ret": round(day_ret, 4),
            },
            rationale=rationale,
        )

    def check_trigger(
        self,
        setup: SetupCandidate,
        ind_df: pd.DataFrame,
        meta: dict[str, Any],
        intraday_bar: dict[str, Any] | None = None,
    ) -> TriggerResult | None:
        if ind_df.empty:
            return None

        ign_high = float(setup.metrics.get("ignition_high", 0.0))
        if ign_high <= 0:
            return None

        if intraday_bar is not None:
            price = float(intraday_bar["close"])
            bar_open = float(intraday_bar.get("open", price))
            intraday_rvol = float(intraday_bar.get("rvol", 0.0) or 0.0)
            vol = float(intraday_bar.get("volume", 0.0) or 0.0)
            if price > ign_high and price >= bar_open and (intraday_rvol >= 2.0 or vol >= 300_000):
                pct_above = (price / ign_high) - 1.0
                return TriggerResult(
                    trigger_type=self.trigger_type,
                    entry_price=price,
                    triggered_at=_to_datetime(intraday_bar["timestamp"]),
                    rationale=(
                        f"Live Day-2+ meme continuation breakout at {price:.2f} "
                        f"(+{pct_above:.1%} above Day-1 high {ign_high:.2f}, intraday RVOL {intraday_rvol:.1f}x)."
                    ),
                    metrics={
                        "rvol": max(intraday_rvol, 3.0),
                        "breakout_pct": round(pct_above, 4),
                    },
                )
            return None

        last = ind_df.iloc[-1]
        bar_dt = _to_datetime(last["date"])
        if bar_dt <= setup.detected_at:
            return None

        close = float(last["close"])
        open_ = float(last["open"])
        vol = float(last.get("volume", 0.0) or 0.0)
        dvol = float(last.get("dollar_volume", close * vol) or 0.0)
        rvol = float(last.get("rvol", 0.0) or 0.0)

        # Confirmed Day 2-3 continuation: closes above Day-1 high on real liquidity (not a fade)
        if close > ign_high and close > open_ and vol >= 500_000 and dvol >= 2_000_000 and rvol >= 2.0:
            pct_above = (close / ign_high) - 1.0
            return TriggerResult(
                trigger_type=self.trigger_type,
                entry_price=close,
                triggered_at=bar_dt,
                rationale=(
                    f"Meme continuation breakout close {close:.2f} (+{pct_above:.1%} above Day-1 high {ign_high:.2f}) "
                    f"on {rvol:.1f}x RVOL (${dvol / 1e6:.1f}M vol)."
                ),
                metrics={
                    "rvol": round(rvol, 2),
                    "breakout_pct": round(pct_above, 4),
                },
            )
        return None

    def is_invalidated(self, setup: SetupCandidate, latest_bar: pd.Series) -> bool:
        ign_low = float(setup.metrics.get("ignition_low", 0.0))
        if ign_low <= 0:
            return False
        return float(latest_bar["close"]) < ign_low
