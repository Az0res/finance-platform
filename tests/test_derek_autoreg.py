"""Unit tests for Strategy 4 (Derek Banas AutoReg Forecast) and human-readable UI strategy names."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from app.ui_components import exit_reason_label, strategy_label, trigger_label
from platform_core.config import load_config
from platform_core.indicators import compute_all_indicators
from platform_core.strategies.derek_autoreg import (
    DerekAutoregForecast,
    compute_autoreg_projected_roi,
)


def test_autoreg_projected_roi_is_scale_invariant_and_detects_uptrend() -> None:
    # Smooth accelerating exponential uptrend -> AR(160) should project positive 40d ROI
    t = np.arange(320, dtype=np.float64)
    prices = 10.0 * np.exp(0.004 * t) + 0.15 * np.sin(t / 5.0)
    roi_1 = compute_autoreg_projected_roi(prices, lags=160, horizon=40, ridge=0.3)
    roi_scaled = compute_autoreg_projected_roi(prices * 25.0, lags=160, horizon=40, ridge=0.3)

    assert roi_1 is not None
    assert roi_scaled is not None
    assert roi_1 > 0.10
    assert abs(roi_1 - roi_scaled) < 1e-6


def test_derek_autoreg_strategy_arms_triggers_and_invalidates() -> None:
    cfg = load_config()
    n = 280
    dates = pd.bdate_range(end=date(2026, 12, 11), periods=n)
    t = np.arange(n, dtype=np.float64)
    # Accelerating trend so AR(160) 40-day projection exceeds +25%
    close = 5.0 * np.exp(0.008 * t) + 0.05 * np.sin(t / 4.0)
    open_ = close * 0.992
    high = close * 1.008
    low = close * 0.985
    vol = np.full(n, 400_000, dtype=np.float64)

    # Bar -2: bullish setup bar with RVOL >= 1.5x
    open_[-2] = close[-2] * 0.98
    high[-2] = close[-2] * 1.005
    low[-2] = close[-2] * 0.975
    vol[-2] = 900_000

    # Bar -1: breakout confirmation bar above setup resistance with RVOL >= 1.5x
    close[-1] = high[-2] * 1.03
    open_[-1] = high[-2] * 1.002
    high[-1] = close[-1] * 1.005
    low[-1] = open_[-1] * 0.995
    vol[-1] = 1_100_000

    df = pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "adj_close": close,
            "volume": vol,
            "dollar_volume": close * vol,
        }
    )
    ind = compute_all_indicators(df, cfg.indicators)
    meta = {"market": "US", "market_cap": 800_000_000, "market_cap_tier": "small"}
    strat = DerekAutoregForecast()

    setup = strat.detect_setup("CEI", ind.iloc[:-1], meta)
    assert setup is not None
    assert setup.strategy_id == "derek_autoreg_forecast"
    assert setup.metrics["projected_60d_roi"] >= 0.25

    trig = strat.check_trigger(setup, ind, meta)
    assert trig is not None
    assert trig.trigger_type == "breakout"
    assert trig.entry_price == float(close[-1])

    # Invalidation when price crashes below SMA50
    bad_bar = ind.iloc[-1].copy()
    bad_bar["close"] = setup.metrics["sma50"] * 0.90
    assert strat.is_invalidated(setup, bad_bar) is True


def test_human_readable_ui_labels() -> None:
    assert strategy_label("squeeze_accumulation_breakout") == "Bollinger Squeeze Breakout"
    assert strategy_label("post_surge_pullback") == "Post-Surge Pullback Bounce"
    assert strategy_label("meme_ignition_breakout") == "🚀 Meme Spike Continuation"
    assert strategy_label("derek_autoreg_forecast") == "Derek Banas AutoReg Forecast"
    assert trigger_label("pullback") == "Pullback Bounce"
    assert exit_reason_label("scale_out(1)+trailing_stop") == "1x Scale-Out + Trailing Stop"
