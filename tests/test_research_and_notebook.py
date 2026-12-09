"""Unit tests for ad-hoc AI research persistence, Plotly charts, and .ipynb generation."""
from __future__ import annotations

import json
from pathlib import Path

import nbformat

from app.charts import build_price_chart
from app.data_access import load_sentiment_history, load_ticker_daily_indicators, load_triggered_signals
from platform_core.config import load_config
from platform_core.engine import run_daily_scan
from platform_core.ingest import run_incremental_ingest
from platform_core.notebook_gen import build_ticker_notebook_bytes
from research.providers import HeuristicFallbackProvider
from research.sentiment import run_ticker_research
from scripts.make_sample_data import build_synthetic


def test_research_persistence_chart_and_notebook_export(tmp_path: Path) -> None:
    build_synthetic(tmp_path)
    cfg = load_config(
        raw_dir=tmp_path / "raw",
        lists_dir=tmp_path / "tickers",
        analytics_dir=tmp_path / "analytics",
    )
    run_incremental_ingest(cfg)
    run_daily_scan(cfg)

    # 1. Ad-hoc AI research persists to DuckDB sentiment_queries (offline heuristic test)
    res = run_ticker_research(
        ticker="MEME",
        cfg=cfg,
        fetch_live=False,
        include_options=False,
        provider=HeuristicFallbackProvider(),
    )
    assert res.ticker == "MEME"
    assert 1.0 <= res.hype_score <= 10.0

    hist = load_sentiment_history(cfg, ticker="MEME")
    assert len(hist) == 1
    assert hist.iloc[0]["query_id"] == res.query_id

    # 2. Derek Banas Plotly chart builds cleanly with Bollinger + Ichimoku + Signal overlays
    sigs = load_triggered_signals(cfg, status="open")
    meme_sig = sigs[sigs["ticker"] == "MEME"].iloc[0].to_dict()
    ind = load_ticker_daily_indicators(cfg, "MEME")
    fig = build_price_chart(ind.tail(120), ticker="MEME", signal=meme_sig)
    trace_names = {t.name for t in fig.data}
    assert "Price" in trace_names
    assert "BB Upper" in trace_names
    assert "Senkou A" in trace_names
    assert "Kijun-sen (26)" in trace_names

    # 3. Downloadable .ipynb parses as valid nbformat v4 containing the ticker & signal
    nb_bytes = build_ticker_notebook_bytes("MEME", signal=meme_sig)
    nb = nbformat.reads(nb_bytes.decode("utf-8"), as_version=4)
    assert len(nb.cells) >= 4
    full_src = "\n".join(c.source for c in nb.cells)
    assert "MEME" in full_src
    assert meme_sig["signal_id"] in full_src
    json.loads(nb_bytes.decode("utf-8"))
