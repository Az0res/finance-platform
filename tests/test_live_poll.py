"""Unit tests for the 15-minute live intraday trigger poller (offline mock fetcher)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from platform_core.config import load_config
from platform_core.db import connect_db
from platform_core.engine import run_daily_scan
from platform_core.ingest import run_incremental_ingest
from platform_core.live_poll import run_intraday_poll
from scripts.make_sample_data import build_synthetic


def test_intraday_poll_promotes_arming_setup_on_live_breakout(tmp_path: Path) -> None:
    build_synthetic(tmp_path)
    cfg = load_config(
        raw_dir=tmp_path / "raw",
        lists_dir=tmp_path / "tickers",
        analytics_dir=tmp_path / "analytics",
    )
    run_incremental_ingest(cfg)
    run_daily_scan(cfg)

    # Confirm SQUE is arming in setup_candidates and NOT yet triggered
    with connect_db(cfg.paths.duckdb_path, read_only=True) as conn:
        active = {
            r[0] for r in conn.execute("SELECT ticker FROM setup_candidates WHERE status = 'active'").fetchall()
        }
        triggered_before = {
            r[0] for r in conn.execute("SELECT ticker FROM triggered_signals WHERE status = 'open'").fetchall()
        }
    assert "SQUE" in active
    assert "SQUE" not in triggered_before

    daily = pd.read_parquet(cfg.paths.daily_parquet)
    sque_last = float(daily[daily["ticker"] == "SQUE"]["high"].tail(20).max())

    def mock_fetcher(tickers: list[str]) -> dict:
        assert "SQUE" in tickers
        return {
            "SQUE": {
                "timestamp": datetime(2026, 12, 10, 15, 15),
                "open": sque_last * 1.005,
                "high": sque_last * 1.04,
                "low": sque_last * 1.00,
                "close": sque_last * 1.035,
                "volume": 900_000,
                "rvol": 2.4,
            }
        }

    stats = run_intraday_poll(cfg, fetcher=mock_fetcher, now_utc=datetime(2026, 12, 10, 15, 16))
    assert stats.new_triggers == 1

    with connect_db(cfg.paths.duckdb_path, read_only=True) as conn:
        row = conn.execute(
            "SELECT trigger_source, trigger_type, status FROM triggered_signals WHERE ticker = 'SQUE'"
        ).fetchone()
    assert row is not None
    assert row[0] == "intraday_poll"
    assert row[1] == "breakout"
    assert row[2] == "open"
