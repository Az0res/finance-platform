"""Unit tests for Stage 1 universe filtering (micro/small/mid caps across US + EU)."""
from __future__ import annotations

from pathlib import Path

from platform_core.config import load_config
from platform_core.ingest import run_incremental_ingest
from platform_core.universe import get_eligible_universe
from scripts.make_sample_data import build_synthetic


def test_universe_filters_caps_liquidity_and_history(tmp_path: Path) -> None:
    build_synthetic(tmp_path)
    cfg = load_config(
        raw_dir=tmp_path / "raw",
        lists_dir=tmp_path / "tickers",
        analytics_dir=tmp_path / "analytics",
    )
    run_incremental_ingest(cfg)

    eligible = get_eligible_universe(cfg)
    tickers = set(eligible["ticker"])

    # Micro, small, and mid caps across US, London, Euronext, Xetra should pass
    assert {"MEME", "PUMP", "SQUE", "MIDC", "NA", "RR.L", "TIN.L", "AL2SI.PA", "02H0.DE"} <= tickers

    # Large/mega caps (>10B), illiquid penny stocks, and short-history IPOs must be excluded
    assert "AAPL" not in tickers
    assert "MEGA.PA" not in tickers
    assert "DEAD" not in tickers
    assert "NEWIPO" not in tickers
