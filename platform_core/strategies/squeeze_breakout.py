"""Strategy 1: Squeeze / Accumulation Breakout.

Stage 2 (Latent Setup):
  - Bollinger Band squeeze (60-day bandwidth percentile <= 0.30)
  - Accumulation volume footprint (recent up-day RVOL >= 1.8 or strong up/down vol ratio)
  - Constructive Ichimoku structure (near/above Kijun-sen or inside/above cloud)
  - No blow-off spike yet on the setup bar

Stage 3 (Breakout Trigger):
  - Price breaks cleanly above setup consolidation resistance (and/or upper Bollinger Band)
  - Confirming volume (RVOL >= 1.6 on daily bar, or intraday breakout with momentum)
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


class SqueezeAccumulationBreakout(BaseStrategy):
    strategy_id = "squeeze_accumulation_breakout"
    display_name = "Bollinger Squeeze Breakout"
    version = "1.2.1"
    trigger_type = "breakout"
    setup_validity_days = 5

    def detect_setup(
        self,
        ticker: str,
        ind_df: pd.DataFrame,
        meta: dict[str, Any],
    ) -> SetupCandidate | None:
        if len(ind_df) < 60:
            return None

        # US empirical liquidity & cap filter: US squeeze breakouts outperform with >= 300M cap
        # and >= $5M/day median dollar volume (EU markets keep standard Stage 1 floors).
        market = str(meta.get("market") or "")
        if market == "US":
            mc = meta.get("market_cap")
            if mc is not None and pd.notna(mc) and 0 < float(mc) < 300_000_000:
                return None
            if "dollar_volume" in ind_df.columns:
                med_dvol = float(ind_df["dollar_volume"].tail(20).median())
                if pd.notna(med_dvol) and med_dvol < 5_000_000:
                    return None

        last = ind_df.iloc[-1]
        recent_5 = ind_df.iloc[-5:]
        recent_7 = ind_df.iloc[-7:]
        box_window = ind_df.iloc[-15:]

        bw_rank = last.get("bb_bw_rank")
        min_bw_5 = recent_5["bb_bw_rank"].min() if "bb_bw_rank" in recent_5 else float("nan")
        if pd.isna(bw_rank) or pd.isna(min_bw_5):
            return None
        if float(min_bw_5) > 0.22 or float(bw_rank) > 0.30:
            return None

        # Avoid arming on a bar that already had a huge breakout blow-off
        last_ret = float(last.get("daily_return", 0.0) or 0.0)
        if last_ret >= 0.06:
            return None

        # Accumulation footprint: abnormal volume on an up-day in last 7 bars OR strong up/down vol ratio
        up_days = recent_7[recent_7["close"] >= recent_7["open"]]
        max_accum_rvol = float(up_days["rvol"].max()) if not up_days.empty and up_days["rvol"].notna().any() else 0.0
        ud_ratio = float(last.get("up_down_vol_ratio_10", 0.0) or 0.0)
        if max_accum_rvol < 2.2 and ud_ratio < 1.65:
            return None

        # Constructive Ichimoku structure: must be inside/above cloud and near/above Kijun-sen
        kijun = last.get("kijun_sen")
        close = float(last["close"])
        pvc = str(last.get("price_vs_cloud", "unknown"))
        if pvc == "below":
            return None
        if pd.notna(kijun) and close < float(kijun) * 0.99:
            return None

        resistance = float(box_window["high"].max())
        support = float(box_window["low"].min())
        detected_at = _to_datetime(last["date"])
        expires_at = detected_at + timedelta(days=8)  # ~5 trading days

        rationale = (
            f"Bollinger squeeze (BW rank {float(bw_rank):.0%}), "
            f"accumulation volume (max up-day RVOL {max_accum_rvol:.1f}x, 10d U/D ratio {ud_ratio:.2f}), "
            f"Ichimoku {pvc}, resistance at {resistance:.2f}."
        )
        return SetupCandidate(
            setup_id=make_setup_id(ticker, self.strategy_id, detected_at),
            ticker=ticker,
            strategy_id=self.strategy_id,
            strategy_version=self.version,
            detected_at=detected_at,
            expires_at=expires_at,
            metrics={
                "resistance_level": round(resistance, 6),
                "support_level": round(support, 6),
                "setup_bw_rank": round(float(bw_rank), 4),
                "max_accum_rvol": round(max_accum_rvol, 3),
                "up_down_vol_ratio_10": round(ud_ratio, 3),
                "price_vs_cloud": pvc,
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

        resistance = float(setup.metrics.get("resistance_level", 0.0))
        if resistance <= 0:
            return None

        if intraday_bar is not None:
            price = float(intraday_bar["close"])
            bar_open = float(intraday_bar.get("open", price))
            intraday_rvol = float(intraday_bar.get("rvol", 0.0) or 0.0)
            bb_upper = float(ind_df.iloc[-1].get("bb_upper") or 0.0)
            if price > resistance and price >= bar_open and (intraday_rvol >= 1.5 or price >= max(resistance * 1.01, bb_upper)):
                return TriggerResult(
                    trigger_type=self.trigger_type,
                    entry_price=price,
                    triggered_at=_to_datetime(intraday_bar["timestamp"]),
                    rationale=(
                        f"Intraday breakout above squeeze resistance {resistance:.2f} "
                        f"at {price:.2f} (intraday RVOL {intraday_rvol:.1f}x)."
                    ),
                    metrics={
                        "rvol": max(intraday_rvol, 1.8),
                        "setup_bw_rank": setup.metrics.get("setup_bw_rank"),
                        "breakout_pct": round((price / resistance) - 1.0, 4),
                    },
                )
            return None

        last = ind_df.iloc[-1]
        bar_dt = _to_datetime(last["date"])
        if bar_dt <= setup.detected_at:
            return None

        close = float(last["close"])
        open_ = float(last["open"])
        high = float(last["high"])
        low = float(last["low"])
        rvol = float(last.get("rvol", 0.0) or 0.0)
        bb_upper = last.get("bb_upper")

        broke_resistance = close > resistance * 1.005
        broke_bb = pd.notna(bb_upper) and close > float(bb_upper)
        close_pos = (close - low) / (high - low) if high > low else 1.0
        day_ret = float(last.get("daily_return", 0.0) or 0.0)
        # Avoid chasing extreme >12% single-day blow-off spikes that immediately mean-revert
        if broke_resistance and broke_bb and close > open_ and close_pos >= 0.50 and rvol >= 2.3 and day_ret <= 0.12:
            breakout_pct = (close / resistance) - 1.0
            return TriggerResult(
                trigger_type=self.trigger_type,
                entry_price=close,
                triggered_at=bar_dt,
                rationale=(
                    f"Breakout close {close:.2f} (+{breakout_pct:.1%} above resistance {resistance:.2f} "
                    f"and upper Bollinger Band) on confirming volume (RVOL {rvol:.1f}x)."
                ),
                metrics={
                    "rvol": round(rvol, 3),
                    "setup_bw_rank": setup.metrics.get("setup_bw_rank"),
                    "breakout_pct": round(breakout_pct, 4),
                },
            )
        return None

    def is_invalidated(self, setup: SetupCandidate, latest_bar: pd.Series) -> bool:
        support = float(setup.metrics.get("support_level", 0.0))
        if support <= 0:
            return False
        return float(latest_bar["close"]) < support * 0.96
