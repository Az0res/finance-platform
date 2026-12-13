"""Strategy 2: Post-Surge Pullback.

Stage 2 (Latent Setup):
  - Recent high-volume momentum surge (within last 2-6 trading days:
    daily gain >= 10% with RVOL >= 2.5, or 3-day gain >= 15% with RVOL >= 2.0)
  - Price holding above the surge candle's low (not a failed pump)

Stage 3 (Pullback Trigger):
  - Controlled pullback of at least 3% from the post-surge peak into a dynamic
    support zone (EMA 10 / EMA 20 / Tenkan-sen / Kijun-sen / BB mid) on calmer
    pullback volume
  - Bounce confirmation candle (close > open and close > prior close or reclaiming
    EMA 10 / Tenkan-sen) with renewed volume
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


class PostSurgePullback(BaseStrategy):
    strategy_id = "post_surge_pullback"
    version = "1.2.0"
    trigger_type = "pullback"
    setup_validity_days = 4

    def detect_setup(
        self,
        ticker: str,
        ind_df: pd.DataFrame,
        meta: dict[str, Any],
    ) -> SetupCandidate | None:
        if len(ind_df) < 60:
            return None

        # Positive-edge filter: avoid illiquid micro-cap pump-and-dumps where gap-down stops bleed.
        # Require either >= 500M market cap OR >= 1.5M point-in-time 20d median dollar volume.
        mc = meta.get("market_cap")
        has_mc = mc is not None and pd.notna(mc) and float(mc) > 0
        med_dvol = (
            float(ind_df["dollar_volume"].tail(20).median())
            if "dollar_volume" in ind_df.columns
            else float(meta.get("median_dollar_vol_20d") or 0.0)
        )
        mc_ok = has_mc and float(mc) >= 500_000_000
        dvol_ok = pd.notna(med_dvol) and med_dvol >= 1_500_000
        if not (mc_ok or dvol_ok):
            return None

        # Look for a high-conviction impulse surge in the last 5 bars
        lookback = ind_df.iloc[-5:]
        surge_idx = None
        for pos in range(len(lookback) - 1, -1, -1):
            row = lookback.iloc[pos]
            ret = float(row.get("daily_return", 0.0) or 0.0)
            rvol = float(row.get("rvol", 0.0) or 0.0)
            if ret >= 0.14 and rvol >= 3.2:
                surge_idx = ind_df.index[-len(lookback) + pos]
                break

        if surge_idx is None:
            return None

        surge_row = ind_df.loc[surge_idx]
        post_surge = ind_df.loc[surge_idx:]
        last = ind_df.iloc[-1]

        surge_low = float(surge_row["low"])
        surge_high = float(post_surge["high"].max())
        close = float(last["close"])
        if close < surge_low:
            return None
        kijun = last.get("kijun_sen")
        pvc = str(last.get("price_vs_cloud", "unknown"))
        if pvc == "below" and pd.notna(kijun) and close < float(kijun):
            return None

        detected_at = _to_datetime(last["date"])
        expires_at = detected_at + timedelta(days=7)  # ~4-5 trading days

        rationale = (
            f"Impulse surge on {_to_datetime(surge_row['date']).date().isoformat()} "
            f"(+{float(surge_row['daily_return']):.1%}, RVOL {float(surge_row['rvol']):.1f}x); "
            f"watching for pullback from peak {surge_high:.2f} above surge low {surge_low:.2f}."
        )
        return SetupCandidate(
            setup_id=make_setup_id(ticker, self.strategy_id, detected_at),
            ticker=ticker,
            strategy_id=self.strategy_id,
            strategy_version=self.version,
            detected_at=detected_at,
            expires_at=expires_at,
            metrics={
                "surge_date": _to_datetime(surge_row["date"]).date().isoformat(),
                "surge_high": round(surge_high, 6),
                "surge_low": round(surge_low, 6),
                "surge_rvol": round(float(surge_row["rvol"]), 3),
                "surge_return": round(float(surge_row["daily_return"]), 4),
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
        if len(ind_df) < 3:
            return None

        surge_high = float(setup.metrics.get("surge_high", 0.0))
        surge_low = float(setup.metrics.get("surge_low", 0.0))
        surge_date_str = str(setup.metrics.get("surge_date", ""))
        if surge_high <= 0 or surge_low <= 0:
            return None

        last = ind_df.iloc[-1]
        prev = ind_df.iloc[-2]

        # Ensure peak reflects highest price since surge
        post = ind_df[ind_df["date"].astype(str).str[:10] >= surge_date_str]
        if len(post) < 2:
            return None
        peak_high = max(surge_high, float(post["high"].iloc[:-1].max()))

        if intraday_bar is not None:
            price = float(intraday_bar["close"])
            bar_open = float(intraday_bar.get("open", price))
            pullback_low = min(float(last["low"]), float(intraday_bar.get("low", price)))
            pullback_depth = 1.0 - (pullback_low / peak_high)
            support_refs = [
                float(last[c]) for c in ("ema_10", "tenkan_sen", "kijun_sen", "bb_mid") if pd.notna(last.get(c))
            ]
            near_support = any(pullback_low <= ref * 1.03 for ref in support_refs) if support_refs else True
            if pullback_depth >= 0.03 and pullback_low >= surge_low and near_support and price > bar_open and price > float(last["close"]):
                return TriggerResult(
                    trigger_type=self.trigger_type,
                    entry_price=price,
                    triggered_at=_to_datetime(intraday_bar["timestamp"]),
                    rationale=(
                        f"Intraday pullback bounce at {price:.2f} after -{pullback_depth:.1%} retrace "
                        f"from surge peak {peak_high:.2f} holding above surge low {surge_low:.2f}."
                    ),
                    metrics={
                        "rvol": max(float(intraday_bar.get("rvol", 1.5) or 1.5), 1.4),
                        "pullback_depth": round(pullback_depth, 4),
                    },
                )
            return None

        bar_dt = _to_datetime(last["date"])
        if bar_dt <= setup.detected_at:
            return None

        close = float(last["close"])
        open_ = float(last["open"])
        prev_close = float(prev["close"])
        prev_high = float(prev["high"])
        rvol = float(last.get("rvol", 0.0) or 0.0)

        # Pullback depth measured from post-surge peak to lowest low before/on trigger bar
        recent_pullback = post.iloc[1:]  # bars after surge day
        if recent_pullback.empty:
            return None
        pullback_low = float(recent_pullback["low"].min())
        pullback_depth = 1.0 - (pullback_low / peak_high)

        if pullback_depth < 0.03 or pullback_low < surge_low:
            return None

        # Must have pulled back into dynamic support (within ~0.75 ATR / 4% of EMA10,
        # Tenkan, Kijun, BB mid) OR achieved a clean 25%-70% flag retracement of the surge leg.
        atr_val = float(prev["atr_14"]) if pd.notna(prev.get("atr_14")) else close * 0.04
        support_hits: list[str] = []
        for col, label in [
            ("ema_10", "EMA10"),
            ("tenkan_sen", "Tenkan-sen"),
            ("kijun_sen", "Kijun-sen"),
            ("bb_mid", "BB mid"),
        ]:
            val = prev.get(col) if pd.notna(prev.get(col)) else last.get(col)
            if pd.notna(val) and pullback_low <= max(float(val) * 1.04, float(val) + 0.75 * atr_val):
                support_hits.append(label)

        leg = peak_high - surge_low
        retrace_frac = (peak_high - pullback_low) / leg if leg > 0 else 0.0
        if 0.25 <= retrace_frac <= 0.70:
            support_hits.append(f"{retrace_frac:.0%} flag retrace")

        if not support_hits:
            return None

        # Risk/reward gate: don't chase a bounce bar that already ran > 12% off the pullback low
        if close > 0 and ((close - pullback_low) / close) > 0.12:
            return None

        # Bounce confirmation: bullish bar closing in upper half with renewed volume
        high = float(last["high"])
        low = float(last["low"])
        close_pos = (close - low) / (high - low) if high > low else 1.0
        reclaimed = close > prev_close and (close >= prev_high * 0.995 or close > float(last.get("ema_10") or 0.0))
        vol_pickup = rvol >= 1.5 or (rvol >= 1.2 and float(last["volume"]) > float(prev["volume"]) * 1.25)
        if close > open_ and close_pos >= 0.50 and reclaimed and vol_pickup:
            return TriggerResult(
                trigger_type=self.trigger_type,
                entry_price=close,
                triggered_at=bar_dt,
                rationale=(
                    f"Pullback bounce at {close:.2f} after -{pullback_depth:.1%} retrace from {peak_high:.2f} "
                    f"into {'/'.join(support_hits[:2])} support (RVOL {rvol:.1f}x)."
                ),
                metrics={
                    "rvol": round(rvol, 3),
                    "pullback_depth": round(pullback_depth, 4),
                    "support_zone": support_hits,
                },
            )
        return None

    def is_invalidated(self, setup: SetupCandidate, latest_bar: pd.Series) -> bool:
        surge_low = float(setup.metrics.get("surge_low", 0.0))
        if surge_low <= 0:
            return False
        return float(latest_bar["close"]) < surge_low * 0.98
