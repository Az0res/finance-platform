"""End-to-end tests for the two-stage daily engine and historical backfill."""
from __future__ import annotations

from pathlib import Path

from platform_core.backfill import run_historical_backfill, summarize_kpis
from platform_core.config import load_config
from platform_core.db import connect_db
from platform_core.engine import run_daily_scan
from platform_core.ingest import run_incremental_ingest
from scripts.make_sample_data import build_synthetic


def test_daily_engine_separates_latent_setups_from_triggered_signals(tmp_path: Path) -> None:
    build_synthetic(tmp_path)
    cfg = load_config(
        raw_dir=tmp_path / "raw",
        lists_dir=tmp_path / "tickers",
        analytics_dir=tmp_path / "analytics",
    )
    run_incremental_ingest(cfg)

    stats1 = run_daily_scan(cfg)
    assert stats1.tickers_checked == 9
    assert stats1.new_triggers >= 2

    with connect_db(cfg.paths.duckdb_path, read_only=True) as conn:
        triggered_tickers = {
            r[0] for r in conn.execute("SELECT ticker FROM triggered_signals WHERE status = 'open'").fetchall()
        }
        active_setup_tickers = {
            r[0] for r in conn.execute("SELECT ticker FROM setup_candidates WHERE status = 'active'").fetchall()
        }

    # MEME and PUMP must surface in triggered_signals
    assert "MEME" in triggered_tickers
    assert "PUMP" in triggered_tickers
    # SQUE (compression without breakout) must stay internal in setup_candidates ONLY
    assert "SQUE" in active_setup_tickers
    assert "SQUE" not in triggered_tickers

    # Re-running the same day must be idempotent (0 duplicate triggers)
    stats2 = run_daily_scan(cfg)
    assert stats2.new_triggers == 0


def test_historical_backfill_and_kpi_summary(tmp_path: Path) -> None:
    build_synthetic(tmp_path)
    cfg = load_config(
        raw_dir=tmp_path / "raw",
        lists_dir=tmp_path / "tickers",
        analytics_dir=tmp_path / "analytics",
    )
    run_incremental_ingest(cfg)

    bf = run_historical_backfill(cfg, lookback_days=200)
    assert bf.tickers_processed == 9
    assert bf.open_signals >= 2
    assert bf.active_setups >= 1

    kpis = summarize_kpis(cfg)
    assert list(kpis.columns) == [
        "strategy_id",
        "rank",
        "trades",
        "win_rate_pct",
        "avg_return_pct",
        "median_return_pct",
        "avg_mfe_pct",
        "avg_mae_pct",
        "profit_factor",
        "avg_hold_days",
    ]
