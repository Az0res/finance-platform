"""Unit tests for Derek Banas indicators (Bollinger Bands, Ichimoku, RVOL, ATR)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from platform_core.config import load_config
from platform_core.indicators import compute_all_indicators
from platform_core.ingest import run_incremental_ingest
from scripts.make_sample_data import build_synthetic


def test_bollinger_squeeze_and_ichimoku_no_lookahead(tmp_path: Path) -> None:
    build_synthetic(tmp_path)
    cfg = load_config(
        raw_dir=tmp_path / "raw",
        lists_dir=tmp_path / "tickers",
        analytics_dir=tmp_path / "analytics",
    )
    run_incremental_ingest(cfg)
    daily = pd.read_parquet(cfg.paths.daily_parquet)

    # SQUE has a 25-day tight Bollinger squeeze at the end -> low bandwidth rank
    sque = daily[daily["ticker"] == "SQUE"].sort_values("date").reset_index(drop=True)
    ind = compute_all_indicators(sque, cfg.indicators)

    for col in [
        "bb_mid",
        "bb_upper",
        "bb_lower",
        "bb_bandwidth",
        "bb_bw_rank",
        "tenkan_sen",
        "kijun_sen",
        "senkou_span_a",
        "senkou_span_b",
        "cloud_top",
        "cloud_bottom",
        "price_vs_cloud",
        "chikou_above_past_price",
        "rvol",
        "atr_14",
        "rolling_sharpe",
    ]:
        assert col in ind.columns

    # Compression should put bandwidth percentile in the bottom quartile
    assert float(ind["bb_bw_rank"].iloc[-2]) < 0.30

    # Strict anti-lookahead check: altering bars after index `cutoff` must NOT change
    # signal-usable indicator values at `cutoff` (only `chikou_plot` is visual-only).
    cutoff = 180
    tampered = sque.copy()
    tampered.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 5.0
    tampered.loc[cutoff + 1 :, "volume"] *= 10.0
    ind_tampered = compute_all_indicators(tampered, cfg.indicators)

    signal_cols = [
        "bb_mid",
        "bb_upper",
        "bb_lower",
        "bb_bandwidth",
        "bb_bw_rank",
        "tenkan_sen",
        "kijun_sen",
        "senkou_span_a",
        "senkou_span_b",
        "cloud_top",
        "cloud_bottom",
        "chikou_above_past_price",
        "rvol",
        "atr_14",
    ]
    for col in signal_cols:
        v1 = ind.loc[cutoff, col]
        v2 = ind_tampered.loc[cutoff, col]
        assert v1 == v2 or (pd.isna(v1) and pd.isna(v2)), f"Lookahead detected in {col}"
