"""Unit tests for automatic hypothetical exit modelling."""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from platform_core.exits import simulate_exit_over_bars

BASE_CFG = {
    "trailing_stop_atr_mult": 2.0,
    "scale_out_target_pct": 0.15,
    "scale_out_fraction": 0.50,
    "post_scale_trailing_atr_mult": 1.25,
    "momentum_fail_indicator": "kijun",
    "max_holding_trading_days": 5,
}


def _bars(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_trailing_stop_exit() -> None:
    entry_at = datetime(2026, 12, 1)
    future = _bars(
        [
            {"date": "2026-12-02", "open": 100.0, "high": 103.0, "low": 98.0, "close": 101.0, "atr_14": 3.0, "kijun_sen": 95.0},
            {"date": "2026-12-03", "open": 96.0, "high": 97.0, "low": 92.0, "close": 93.0, "atr_14": 3.0, "kijun_sen": 95.0},
        ]
    )
    outcome = simulate_exit_over_bars(100.0, 3.0, entry_at, future, BASE_CFG)
    assert outcome is not None
    assert outcome.exit_reason == "trailing_stop"
    assert outcome.return_pct < 0
    assert outcome.mae_pct <= -7.9


def test_scale_out_then_trailing_stop_blended_return() -> None:
    entry_at = datetime(2026, 12, 1)
    # Day 1 hits +20% (triggers 50% scale-out at +15%, stop tightened to max(100, 120 - 1.25*4 = 115))
    # Day 2 pulls back to 114 -> triggers tightened trailing stop at 115 (+15% on remaining 50%)
    future = _bars(
        [
            {"date": "2026-12-02", "open": 102.0, "high": 120.0, "low": 101.0, "close": 118.0, "atr_14": 4.0, "kijun_sen": 98.0},
            {"date": "2026-12-03", "open": 117.0, "high": 118.0, "low": 114.0, "close": 114.5, "atr_14": 4.0, "kijun_sen": 100.0},
        ]
    )
    outcome = simulate_exit_over_bars(100.0, 4.0, entry_at, future, BASE_CFG)
    assert outcome is not None
    assert outcome.scaled_out is True
    assert outcome.exit_reason == "scale_out+trailing_stop"
    assert abs(outcome.return_pct - 15.0) < 0.2
    assert outcome.mfe_pct == 20.0


def test_momentum_failure_and_max_holding_window() -> None:
    entry_at = datetime(2026, 12, 1)
    # Day 2 closes below Kijun-sen without hitting ATR stop
    future_mom = _bars(
        [
            {"date": "2026-12-02", "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "atr_14": 5.0, "kijun_sen": 100.5},
            {"date": "2026-12-03", "open": 100.5, "high": 101.0, "low": 98.0, "close": 98.5, "atr_14": 5.0, "kijun_sen": 100.0},
        ]
    )
    out_mom = simulate_exit_over_bars(100.0, 5.0, entry_at, future_mom, BASE_CFG)
    assert out_mom is not None
    assert out_mom.exit_reason == "momentum_failure(kijun)"

    # Sideways above Kijun for 5 trading days -> exits on max_holding_window
    future_time = _bars(
        [
            {"date": f"2026-12-0{d}", "open": 101.0, "high": 103.0, "low": 100.0, "close": 102.0, "atr_14": 4.0, "kijun_sen": 95.0}
            for d in range(2, 7)
        ]
    )
    out_time = simulate_exit_over_bars(100.0, 4.0, entry_at, future_time, BASE_CFG)
    assert out_time is not None
    assert out_time.exit_reason == "max_holding_window"
    assert abs(out_time.return_pct - 2.0) < 1e-6


def test_hard_max_stop_loss_cap_bounds_wide_atr() -> None:
    entry_at = datetime(2026, 12, 1)
    # Huge ATR=10 would normally put 1.75x ATR stop at 82.5 (-17.5%),
    # but max_stop_loss_pct=0.07 must cap stop at 93.0 (-7.0%).
    cfg = {**BASE_CFG, "trailing_stop_atr_mult": 1.75, "max_stop_loss_pct": 0.07}
    future = _bars(
        [
            {"date": "2026-12-02", "open": 99.0, "high": 100.0, "low": 91.0, "close": 92.0, "atr_14": 10.0, "kijun_sen": 90.0},
        ]
    )
    outcome = simulate_exit_over_bars(100.0, 10.0, entry_at, future, cfg)
    assert outcome is not None
    assert outcome.exit_reason == "trailing_stop"
    assert abs(outcome.exit_price - 93.0) < 1e-6
    assert abs(outcome.return_pct - (-7.0)) < 1e-6
