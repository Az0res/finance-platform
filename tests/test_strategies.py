"""Unit tests for Stage 2 latent setup vs Stage 3 trigger behavior and ranking."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from platform_core.config import load_config
from platform_core.indicators import compute_all_indicators
from platform_core.ingest import run_incremental_ingest
from platform_core.strategies.base import score_and_rank
from platform_core.strategies.post_surge_pullback import PostSurgePullback
from platform_core.strategies.squeeze_breakout import SqueezeAccumulationBreakout
from scripts.make_sample_data import build_synthetic


def _load_ind(tmp_path: Path, ticker: str):
    build_synthetic(tmp_path)
    cfg = load_config(
        raw_dir=tmp_path / "raw",
        lists_dir=tmp_path / "tickers",
        analytics_dir=tmp_path / "analytics",
    )
    run_incremental_ingest(cfg)
    daily = pd.read_parquet(cfg.paths.daily_parquet)
    meta_df = pd.read_parquet(cfg.paths.meta_parquet).set_index("ticker")
    t_df = daily[daily["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    return compute_all_indicators(t_df, cfg.indicators), meta_df.loc[ticker].to_dict()


def test_squeeze_only_arms_but_does_not_trigger(tmp_path: Path) -> None:
    ind, meta = _load_ind(tmp_path, "SQUE")
    strat = SqueezeAccumulationBreakout()

    setup = strat.detect_setup("SQUE", ind.iloc[:-1], meta)
    assert setup is not None
    assert setup.strategy_id == "squeeze_accumulation_breakout"

    # Without breakout bar, Stage 3 must NOT fire
    trig = strat.check_trigger(setup, ind, meta)
    assert trig is None


def test_squeeze_breakout_triggers_and_ranks(tmp_path: Path) -> None:
    ind, meta = _load_ind(tmp_path, "MEME")
    strat = SqueezeAccumulationBreakout()

    # Setup arms before the breakout bar
    setup = strat.detect_setup("MEME", ind.iloc[:-1], meta)
    assert setup is not None

    # Breakout bar fires Stage 3 trigger
    trig = strat.check_trigger(setup, ind, meta)
    assert trig is not None
    assert trig.trigger_type == "breakout"
    assert trig.entry_price == float(ind.iloc[-1]["close"])

    rank_info = score_and_rank(ind.iloc[-1], meta, trig.metrics)
    assert rank_info.rank in {"strong", "medium", "low"}
    assert rank_info.score >= 48.0
    assert "Volume RVOL=" in rank_info.rationale


def test_post_surge_pullback_arms_and_triggers(tmp_path: Path) -> None:
    ind, meta = _load_ind(tmp_path, "PUMP")
    strat = PostSurgePullback()

    # Setup detects recent surge prior to the final bounce bar
    setup = strat.detect_setup("PUMP", ind.iloc[:-2], meta)
    assert setup is not None
    assert setup.strategy_id == "post_surge_pullback"

    trig = strat.check_trigger(setup, ind, meta)
    assert trig is not None
    assert trig.trigger_type == "pullback"
    assert "Pullback bounce" in trig.rationale
