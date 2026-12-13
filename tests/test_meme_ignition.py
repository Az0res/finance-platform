"""Unit tests for Strategy 3 (meme_ignition_breakout), multi-tier exits, and Meme Rockets catalog."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from platform_core.config import load_config
from platform_core.exits import simulate_exit_over_bars
from platform_core.indicators import compute_all_indicators
from platform_core.ingest import run_incremental_ingest
from platform_core.meme_rockets import build_meme_rockets_catalog
from platform_core.strategies.meme_ignition import MemeIgnitionBreakout
from platform_core.universe import get_eligible_universe, get_meme_ignition_universe


def test_multi_tier_meme_scale_out_exit() -> None:
    entry_at = datetime(2026, 12, 1)
    exit_cfg = {
        "trailing_stop_atr_mult": 2.5,
        "max_stop_loss_pct": 0.15,
        "scale_out_tiers": [[0.50, 0.33], [1.50, 0.33]],
        "post_scale_trailing_atr_mult": 3.0,
        "momentum_fail_indicator": "none",
        "max_holding_trading_days": 15,
    }
    # Day 1 hits +60% (books 33% at +50%, stop -> breakeven 10.0)
    # Day 2 hits +170% (books 33% at +150%, stop >= Tier 1 price 15.0)
    # Day 3 drops to 14.0 -> stops final 34% out at >= 15.0 (or trailing stop)
    future = pd.DataFrame(
        [
            {"date": "2026-12-02", "open": 10.5, "high": 16.0, "low": 10.2, "close": 15.5, "atr_14": 1.5},
            {"date": "2026-12-03", "open": 16.0, "high": 27.0, "low": 15.8, "close": 25.0, "atr_14": 3.0},
            {"date": "2026-12-04", "open": 24.0, "high": 24.5, "low": 14.0, "close": 14.5, "atr_14": 3.0},
        ]
    )
    out = simulate_exit_over_bars(10.0, 1.0, entry_at, future, exit_cfg)
    assert out is not None
    assert out.scaled_out is True
    assert out.exit_reason == "scale_out(2)+trailing_stop"
    # At least 0.33*50% + 0.33*150% + 0.34*50% = +83% realized return
    assert out.return_pct >= 83.0
    assert out.mfe_pct == 170.0


def test_meme_ignition_dormant_wakeup_and_rockets_catalog(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    data_dir = raw_dir / "data"
    info_dir = raw_dir / "info"
    lists_dir = tmp_path / "tickers"
    for d in (data_dir, info_dir, lists_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create a dormant micro-cap that wakes up with huge volume on Day -2 and breaks out on Day -1
    dates = pd.bdate_range(end=date(2026, 12, 9), periods=80)
    close = np.full(80, 2.0)
    open_ = np.full(80, 2.0)
    high = np.full(80, 2.05)
    low = np.full(80, 1.95)
    vol = np.full(80, 30_000, dtype=np.int64)  # dormant $60k/day (< $250k Stage 1 floor!)

    # Day -2: Day-1 Ignition bar (+45%, RVOL > 50x, $6M+ dollar vol, close near high)
    open_[-2], low[-2], high[-2], close[-2], vol[-2] = 2.05, 2.02, 2.95, 2.90, 2_500_000
    # Day -1: Day-2 Continuation Breakout above Day-1 high (2.95) -> +115% over 2 days!
    open_[-1], low[-1], high[-1], close[-1], vol[-1] = 3.00, 2.95, 4.40, 4.30, 3_500_000

    pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Ticker": "RCKT",
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": vol,
        }
    ).to_csv(data_dir / "RCKT.csv", index=False)

    # Also add a bogus 10,000% zero-liquidity split glitch that MUST be ignored by meme_rockets
    g_close = np.full(80, 0.50)
    g_close[-1] = 500.0
    pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Ticker": "GLCH",
            "Open": g_close,
            "High": g_close,
            "Low": g_close,
            "Close": g_close,
            "Adj Close": g_close,
            "Volume": np.full(80, 500, dtype=np.int64),
        }
    ).to_csv(data_dir / "GLCH.csv", index=False)

    pd.DataFrame(
        [
            {"Ticker": "RCKT", "Name": "Rocket Micro Corp", "ISIN": "", "Exchange": "Nasdaq"},
            {"Ticker": "GLCH", "Name": "Split Glitch Inc", "ISIN": "", "Exchange": "Nasdaq"},
        ]
    ).to_csv(lists_dir / "US.csv", index=False)

    pd.DataFrame(
        [
            {
                "Ticker": "RCKT", "InfoDate": "2026-12-09", "quoteType": "EQUITY",
                "shortName": "Rocket Micro Corp", "currency": "USD",
                "marketCap": 45_000_000, "floatShares": 6_000_000, "shortPercentOfFloat": 0.18,
            },
            {
                "Ticker": "GLCH", "InfoDate": "2026-12-09", "quoteType": "EQUITY",
                "shortName": "Split Glitch Inc", "currency": "USD",
                "marketCap": 5_000_000, "floatShares": 1_000_000, "shortPercentOfFloat": 0.01,
            },
        ]
    ).to_csv(info_dir / "latest.csv", index=False)

    cfg = load_config(raw_dir=raw_dir, lists_dir=lists_dir, analytics_dir=tmp_path / "analytics")
    run_incremental_ingest(cfg)

    # 1. RCKT is excluded from standard Stage 1 universe (dormant <$250k/d),
    #    but INCLUDED in the dedicated meme_ignition wake-up universe
    std_u = get_eligible_universe(cfg)
    meme_u = get_meme_ignition_universe(cfg)
    assert "RCKT" not in set(std_u["ticker"]) if not std_u.empty else True
    assert "RCKT" in set(meme_u["ticker"])
    assert "GLCH" not in set(meme_u["ticker"])

    # 2. Strategy 3 arms on Day -2 and triggers breakout on Day -1
    daily = pd.read_parquet(cfg.paths.daily_dir)
    ind = compute_all_indicators(daily[daily["ticker"] == "RCKT"].sort_values("date").reset_index(drop=True), cfg.indicators)
    meta = meme_u.set_index("ticker").loc["RCKT"].to_dict()
    strat = MemeIgnitionBreakout()

    setup = strat.detect_setup("RCKT", ind.iloc[:-1], meta)
    assert setup is not None
    assert setup.strategy_id == "meme_ignition_breakout"

    trig = strat.check_trigger(setup, ind, meta)
    assert trig is not None
    assert trig.trigger_type == "breakout"
    assert trig.entry_price == 4.30

    # 3. Historical Meme Rockets catalog flags RCKT (>= +100%) and excludes GLCH
    rockets = build_meme_rockets_catalog(cfg)
    assert "RCKT" in set(rockets["ticker"])
    assert "GLCH" not in set(rockets["ticker"])
