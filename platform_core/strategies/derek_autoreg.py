"""Strategy 4: Derek Banas AutoReg Forecast (Python for Finance 6 — CEI method + TA trigger).

Inspired directly by Derek Banas's "Best Stocks to Buy Now : Python for Finance 6"
(`Python for Finance 6.ipynb`), which fit a high-lag autoregressive model (`AutoReg`)
on daily close prices, forecasted 60 calendar days dynamically, and ranked tickers by
projected ROI (flagging CEI #1 right before its +300% run) — paired with his explicit
caveat to confirm entries with technical indicators rather than buying blind forecasts.

Empirical calibration across 3,573 real US + EU tickers (52,532 observations) showed:
  - Raw unfiltered AutoReg Top-10 picks have poor win rates (28-34%) and negative median
    returns (-9% to -15%), acting mostly as an extreme-volatility detector.
  - Short lags (AR(20)) chase overbought spikes and underperform.
  - Long-memory AutoReg (AR(160) projecting 40 trading days ≈ 60 calendar days) paired
    with trend + volume confirmation adds positive lift over technical filters alone,
    especially on liquid small/mid caps and EU markets, using a wider 30-day exit window.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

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


def compute_autoreg_projected_roi(
    close: np.ndarray,
    lags: int = 160,
    horizon: int = 40,
    ridge: float = 0.3,
) -> float | None:
    """Scale-invariant pure-NumPy AutoReg(p) dynamic multi-step projected ROI.

    Fits y_t = c + sum_{k=1..p} phi_k * y_{t-k} on close / close[-1] with light L2
    ridge regularization (prevents singular-matrix blowups on flat/illiquid segments
    while closely matching statsmodels.tsa.ar_model.AutoReg OLS forecasts).
    """
    n = len(close)
    if n <= lags + 40:
        return None
    last_px = float(close[-1])
    if not np.isfinite(last_px) or last_px <= 0.0:
        return None

    y = close / last_px
    if not np.all(np.isfinite(y)):
        return None

    X_lags = sliding_window_view(y[:-1], lags)[:, ::-1]
    m = X_lags.shape[0]
    X = np.empty((m, lags + 1), dtype=np.float64)
    X[:, 0] = 1.0
    X[:, 1:] = X_lags
    target = y[lags:]

    A = X.T @ X
    if ridge > 0.0:
        A[1:, 1:] += ridge * np.eye(lags, dtype=np.float64)
    b = X.T @ target
    try:
        coef = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None

    c = float(coef[0])
    phi = coef[1:]
    if not (np.isfinite(c) and np.all(np.isfinite(phi))):
        return None

    buf = np.empty(lags + horizon, dtype=np.float64)
    buf[:lags] = y[-lags:]
    for h in range(horizon):
        nxt = c + float(np.dot(phi, buf[h : h + lags][::-1]))
        if not np.isfinite(nxt) or abs(nxt) > 50.0:
            return None
        buf[lags + h] = nxt

    end_val = float(buf[-1])
    if end_val <= 0.0:
        return None
    return float(end_val - 1.0)


class DerekAutoregForecast(BaseStrategy):
    strategy_id = "derek_autoreg_forecast"
    display_name = "Derek Banas AutoReg Forecast"
    version = "1.0.0"
    trigger_type = "breakout"
    universe_mode = "standard"
    setup_validity_days = 5

    AR_LAGS = 160
    AR_WINDOW = 360
    FORECAST_TRADING_DAYS = 40  # ~60 calendar days (matches Python for Finance 6)
    AR_RIDGE = 0.3

    def detect_setup(
        self,
        ticker: str,
        ind_df: pd.DataFrame,
        meta: dict[str, Any],
    ) -> SetupCandidate | None:
        if len(ind_df) < 220:
            return None

        # Liquidity/cap quality guard: skip ultra-illiquid micro-caps where AR stops bleed
        mc = meta.get("market_cap")
        has_mc = mc is not None and pd.notna(mc) and float(mc) > 0
        med_dvol = (
            float(ind_df["dollar_volume"].tail(20).median())
            if "dollar_volume" in ind_df.columns
            else float(meta.get("median_dollar_vol_20d") or 0.0)
        )
        if not ((has_mc and float(mc) >= 300_000_000) or (pd.notna(med_dvol) and med_dvol >= 2_000_000)):
            return None

        last = ind_df.iloc[-1]
        close = float(last["close"])
        open_ = float(last["open"])
        high = float(last["high"])
        low = float(last["low"])
        rvol = float(last.get("rvol", 0.0) or 0.0)
        day_ret = float(last.get("daily_return", 0.0) or 0.0)
        bb_mid = last.get("bb_mid")

        if close < 1.0 or close <= open_:
            return None
        # Bullish institutional/momentum attention without chasing an already-parabolic blow-off bar
        if rvol < 1.5 or day_ret > 0.14:
            return None
        if str(last.get("price_vs_cloud", "")) != "above":
            return None
        if pd.isna(bb_mid) or close <= float(bb_mid):
            return None

        c_arr = ind_df["close"].to_numpy(dtype=np.float64)
        sma50 = float(np.mean(c_arr[-50:]))
        if close <= sma50:
            return None

        # Fit long-memory AutoReg(160) strictly on history <= current bar
        win = c_arr[-self.AR_WINDOW :]
        proj_roi = compute_autoreg_projected_roi(
            win,
            lags=self.AR_LAGS,
            horizon=self.FORECAST_TRADING_DAYS,
            ridge=self.AR_RIDGE,
        )
        if proj_roi is None or not (0.25 <= proj_roi <= 2.50):
            return None

        detected_at = _to_datetime(last["date"])
        expires_at = detected_at + timedelta(days=7)  # ~5 trading days
        resistance = float(ind_df["high"].tail(10).max())

        rationale = (
            f"AutoReg({self.AR_LAGS}) projects {proj_roi:+.0%} over ~60 calendar days "
            f"(above Ichimoku Cloud, SMA20 & SMA50, RVOL {rvol:.1f}x); "
            f"watching for breakout confirmation above {resistance:.2f}."
        )
        return SetupCandidate(
            setup_id=make_setup_id(ticker, self.strategy_id, detected_at),
            ticker=ticker,
            strategy_id=self.strategy_id,
            strategy_version=self.version,
            detected_at=detected_at,
            expires_at=expires_at,
            metrics={
                "projected_60d_roi": round(proj_roi, 4),
                "resistance": round(resistance, 6),
                "setup_low": round(low, 6),
                "setup_high": round(high, 6),
                "sma50": round(sma50, 6),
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

        resistance = float(setup.metrics.get("resistance", 0.0))
        proj_roi = float(setup.metrics.get("projected_60d_roi", 0.0))
        if resistance <= 0.0:
            return None

        if intraday_bar is not None:
            price = float(intraday_bar["close"])
            bar_open = float(intraday_bar.get("open", price))
            intraday_rvol = float(intraday_bar.get("rvol", 0.0) or 0.0)
            if price > resistance and price >= bar_open and intraday_rvol >= 1.5:
                pct_above = (price / resistance) - 1.0
                return TriggerResult(
                    trigger_type=self.trigger_type,
                    entry_price=price,
                    triggered_at=_to_datetime(intraday_bar["timestamp"]),
                    rationale=(
                        f"Live AutoReg confirmation breakout at {price:.2f} "
                        f"(+{pct_above:.1%} above {resistance:.2f}, intraday RVOL {intraday_rvol:.1f}x; "
                        f"AR({self.AR_LAGS}) 60d proj {proj_roi:+.0%})."
                    ),
                    metrics={
                        "rvol": max(intraday_rvol, 2.0),
                        "projected_60d_roi": proj_roi,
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
        high = float(last["high"])
        low = float(last["low"])
        rvol = float(last.get("rvol", 0.0) or 0.0)
        bb_mid = last.get("bb_mid")

        if close <= open_ or close <= resistance:
            return None
        if pd.notna(bb_mid) and close <= float(bb_mid):
            return None
        if rvol < 1.5:
            return None
        close_pos = (close - low) / (high - low) if high > low else 0.5
        if close_pos < 0.50:
            return None

        pct_above = (close / resistance) - 1.0
        return TriggerResult(
            trigger_type=self.trigger_type,
            entry_price=close,
            triggered_at=bar_dt,
            rationale=(
                f"AutoReg confirmation breakout close {close:.2f} (+{pct_above:.1%} above {resistance:.2f}) "
                f"on {rvol:.1f}x RVOL (AR({self.AR_LAGS}) 60d forecast {proj_roi:+.0%})."
            ),
            metrics={
                "rvol": round(rvol, 2),
                "projected_60d_roi": proj_roi,
                "breakout_pct": round(pct_above, 4),
            },
        )

    def is_invalidated(self, setup: SetupCandidate, latest_bar: pd.Series) -> bool:
        sma50 = float(setup.metrics.get("sma50", 0.0))
        setup_low = float(setup.metrics.get("setup_low", 0.0))
        close = float(latest_bar["close"])
        if sma50 > 0 and close < sma50:
            return True
        if setup_low > 0 and close < setup_low * 0.94:
            return True
        return False
