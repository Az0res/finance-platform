"""Unit tests for incremental ingestion, GBp normalization, and NA ticker safety."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd

from platform_core.config import load_config
from platform_core.ingest import run_incremental_ingest
from scripts.make_sample_data import build_synthetic


def _make_cfg(tmp_path: Path):
    build_synthetic(tmp_path)
    return load_config(
        raw_dir=tmp_path / "raw",
        lists_dir=tmp_path / "tickers",
        analytics_dir=tmp_path / "analytics",
    )


def test_incremental_ingest_and_gbp_normalization(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    # First run ingests all synthetic tickers across 4 market shards
    stats1 = run_incremental_ingest(cfg)
    assert stats1.scanned_files == 13
    assert stats1.updated_tickers == 13
    assert stats1.shards_written == 4
    assert stats1.total_tickers == 13
    assert {p.stem for p in cfg.paths.daily_dir.glob("*.parquet")} == {"US", "London", "Euronext", "Xetra"}

    # Second run with no file changes does zero re-parsing
    stats2 = run_incremental_ingest(cfg)
    assert stats2.updated_tickers == 0
    assert stats2.shards_written == 0
    assert stats2.total_tickers == 13

    # Touching one US CSV triggers incremental update of ONLY that ticker and ONLY the US shard
    meme_csv = cfg.paths.raw_data_dir / "MEME.csv"
    new_mtime = time.time() + 5.0
    os.utime(meme_csv, (new_mtime, new_mtime))
    stats3 = run_incremental_ingest(cfg)
    assert stats3.updated_tickers == 1
    assert stats3.shards_written == 1
    assert stats3.total_tickers == 13

    # Verify London GBp -> GBP price normalization and "NA" ticker preservation
    daily = pd.read_parquet(cfg.paths.daily_dir)
    meta = pd.read_parquet(cfg.paths.meta_parquet)

    assert "NA" in set(daily["ticker"])
    assert "NA" in set(meta["ticker"])
    assert cfg.paths.summary_parquet.is_file()
    summary = pd.read_parquet(cfg.paths.summary_parquet)
    assert len(summary) == 13
    assert {"market_cap_fmt", "yahoo_url", "rvol", "change_1d_pct"} <= set(summary.columns)

    rr_raw = pd.read_csv(cfg.paths.raw_data_dir / "RR.L.csv")
    rr_cur = daily[daily["ticker"] == "RR.L"]
    assert rr_cur["currency"].iloc[0] == "GBP"
    assert abs(rr_cur["close"].iloc[-1] - rr_raw["Close"].iloc[-1] / 100.0) < 1e-6
