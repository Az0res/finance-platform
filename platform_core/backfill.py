"""Chronological historical backfill to prefill After-Action Reports and compute KPIs."""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import duckdb
import pandas as pd

from platform_core.config import AppConfig, load_config
from platform_core.db import connect_db
from platform_core.exits import build_exit_plan, simulate_exit_over_bars
from platform_core.indicators import compute_all_indicators
from platform_core.strategies.base import SetupCandidate, make_signal_id, score_and_rank
from platform_core.strategies.registry import get_enabled_strategies
from platform_core.universe import get_eligible_universe, get_meme_ignition_universe

log = logging.getLogger("platform.backfill")


@dataclass(frozen=True)
class BackfillStats:
    tickers_processed: int
    closed_reports: int
    open_signals: int
    active_setups: int


def _to_datetime(val: Any) -> datetime:
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.to_pydatetime()


def run_historical_backfill(
    cfg: AppConfig,
    lookback_days: int = 500,
    clear_previous_prefill: bool = True,
) -> BackfillStats:
    """Walk eligible tickers chronologically to prefill historical signals & After-Action Reports."""
    strategies = get_enabled_strategies(cfg)
    std_strats = [s for s in strategies if s.universe_mode == "standard"]
    meme_strats = [s for s in strategies if s.universe_mode == "meme_ignition"]

    std_df = get_eligible_universe(cfg) if std_strats else pd.DataFrame()
    meme_df = (
        get_meme_ignition_universe(cfg, wake_lookback_days=lookback_days)
        if meme_strats
        else pd.DataFrame()
    )
    std_tickers = set(std_df["ticker"].tolist()) if not std_df.empty else set()
    meme_tickers = set(meme_df["ticker"].tolist()) if not meme_df.empty else set()

    combined_frames = [d for d in (std_df, meme_df) if not d.empty]
    if not combined_frames or not strategies:
        return BackfillStats(0, 0, 0, 0)

    eligible = pd.concat(combined_frames, ignore_index=True).drop_duplicates(subset=["ticker"], keep="first")
    meta_map = eligible.set_index("ticker").to_dict("index")
    tickers = eligible["ticker"].tolist()
    batch_size = max(50, int(cfg.ingest.get("scan_batch_size", 400)))
    daily_glob = cfg.paths.daily_parquet_glob

    closed_reports = 0
    open_signals = 0
    active_setups_count = 0

    with connect_db(cfg.paths.duckdb_path) as conn:
        if clear_previous_prefill:
            conn.execute("DELETE FROM after_action_reports WHERE is_historical_prefill = TRUE")
            conn.execute("DELETE FROM triggered_signals WHERE trigger_source = 'historical_prefill'")
            conn.execute("DELETE FROM setup_candidates WHERE status = 'active'")

        mem = duckdb.connect(":memory:")
        try:
            for start in range(0, len(tickers), batch_size):
                batch_tickers = tickers[start : start + batch_size]
                placeholders = ", ".join(f"'{t}'" for t in batch_tickers)
                bars_batch = mem.execute(
                    f"""
                    SELECT * FROM read_parquet('{daily_glob}')
                    WHERE ticker IN ({placeholders})
                    ORDER BY ticker, date
                    """
                ).df()

                for ticker, grp in bars_batch.groupby("ticker", sort=False):
                    t_df = grp.sort_values("date").reset_index(drop=True)
                    if len(t_df) < 35:
                        continue
                    ind = compute_all_indicators(t_df, cfg.indicators)
                    meta = meta_map.get(ticker, {})

                    for strat in strategies:
                        if strat.universe_mode == "standard" and ticker not in std_tickers:
                            continue
                        if strat.universe_mode == "meme_ignition" and ticker not in meme_tickers:
                            continue

                        if strat.universe_mode == "meme_ignition":
                            min_start = 30
                        elif strat.strategy_id == "derek_autoreg_forecast":
                            min_start = 220
                        else:
                            min_start = 60
                        if len(ind) <= min_start:
                            continue
                        start_i = max(min_start, len(ind) - lookback_days)
                        strat_exit_cfg = cfg.exit_config_for(strat.strategy_id)

                        active_setup: SetupCandidate | None = None
                        cooldown_until: datetime | None = None

                        # Vectorized pre-screen to skip bar slicing when a strategy's setup precondition
                        # cannot possibly be met (keeps Pi backfill fast with identical outputs).
                        if strat.strategy_id == "squeeze_accumulation_breakout":
                            possible_mask = (ind["bb_bw_rank"] <= 0.35).fillna(False).to_numpy()
                        elif strat.strategy_id == "post_surge_pullback":
                            surge_bar = (ind["daily_return"] >= 0.14) & (ind["rvol"] >= 3.2)
                            possible_mask = surge_bar.rolling(5, min_periods=1).max().fillna(0).astype(bool).to_numpy()
                        elif strat.strategy_id == "meme_ignition_breakout":
                            possible_mask = (
                                (ind["daily_return"] >= 0.15)
                                & (ind["daily_return"] <= 1.50)
                                & (ind["rvol"] >= 8.0)
                                & (ind["volume"] >= 500_000)
                                & (ind["dollar_volume"] >= 2_000_000)
                            ).fillna(False).to_numpy()
                        elif strat.strategy_id == "derek_autoreg_forecast":
                            sma50 = ind["close"].rolling(50).mean()
                            possible_mask = (
                                (ind["close"] >= 1.0)
                                & (ind["close"] > ind["open"])
                                & (ind["rvol"] >= 1.5)
                                & (ind["daily_return"] <= 0.14)
                                & (ind["price_vs_cloud"] == "above")
                                & (ind["close"] > ind["bb_mid"])
                                & (ind["close"] > sma50)
                            ).fillna(False).to_numpy()
                        else:
                            possible_mask = None

                        dates_arr = ind["date"].to_numpy()

                        for i in range(start_i, len(ind)):
                            if active_setup is None and possible_mask is not None and not possible_mask[i]:
                                continue

                            bar_dt = _to_datetime(dates_arr[i])
                            if cooldown_until is not None and bar_dt <= cooldown_until:
                                continue

                            bar = ind.iloc[i]
                            window_df = ind.iloc[: i + 1]

                            if active_setup is not None:
                                if bar_dt > active_setup.expires_at or strat.is_invalidated(active_setup, bar):
                                    active_setup = None
                                else:
                                    trig = strat.check_trigger(active_setup, window_df, meta)
                                    if trig is not None:
                                        rank_info = score_and_rank(bar, meta, trig.metrics)
                                        signal_id = make_signal_id(ticker, strat.strategy_id, trig.triggered_at)
                                        exit_plan = build_exit_plan(
                                            trig.entry_price,
                                            bar.get("atr_14"),
                                            strat_exit_cfg,
                                        )

                                        future_bars = ind.iloc[i + 1 :]
                                        outcome = simulate_exit_over_bars(
                                            entry_price=trig.entry_price,
                                            entry_atr=bar.get("atr_14"),
                                            entry_at=trig.triggered_at,
                                            future_bars=future_bars,
                                            exit_cfg=strat_exit_cfg,
                                        )

                                        sig_status = "closed" if outcome is not None else "open"
                                        conn.execute(
                                            """
                                            INSERT OR REPLACE INTO setup_candidates (
                                                setup_id, ticker, strategy_id, strategy_version, detected_at,
                                                expires_at, status, setup_metrics_json, setup_rationale
                                            ) VALUES (?, ?, ?, ?, ?, ?, 'triggered', ?, ?)
                                            """,
                                            [
                                                active_setup.setup_id,
                                                ticker,
                                                strat.strategy_id,
                                                strat.version,
                                                active_setup.detected_at,
                                                active_setup.expires_at,
                                                json.dumps(active_setup.metrics),
                                                active_setup.rationale,
                                            ],
                                        )
                                        conn.execute(
                                            """
                                            INSERT OR REPLACE INTO triggered_signals (
                                                signal_id, setup_id, ticker, strategy_id, strategy_version,
                                                triggered_at, trigger_type, trigger_source, rank, score,
                                                entry_price, setup_rationale, trigger_rationale,
                                                rank_rationale, exit_plan_json, status
                                            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'historical_prefill', ?, ?, ?, ?, ?, ?, ?, ?)
                                            """,
                                            [
                                                signal_id,
                                                active_setup.setup_id,
                                                ticker,
                                                strat.strategy_id,
                                                strat.version,
                                                trig.triggered_at,
                                                trig.trigger_type,
                                                rank_info.rank,
                                                rank_info.score,
                                                trig.entry_price,
                                                active_setup.rationale,
                                                trig.rationale,
                                                rank_info.rationale,
                                                json.dumps(exit_plan),
                                                sig_status,
                                            ],
                                        )

                                        if outcome is not None:
                                            conn.execute(
                                                """
                                                INSERT OR REPLACE INTO after_action_reports (
                                                    signal_id, ticker, strategy_id, strategy_version, rank,
                                                    setup_at, triggered_at, trigger_type, entry_price,
                                                    exit_at, exit_price, exit_reason, return_pct,
                                                    holding_hours, mfe_pct, mae_pct, is_historical_prefill
                                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, TRUE)
                                                """,
                                                [
                                                    signal_id,
                                                    ticker,
                                                    strat.strategy_id,
                                                    strat.version,
                                                    rank_info.rank,
                                                    active_setup.detected_at,
                                                    trig.triggered_at,
                                                    trig.trigger_type,
                                                    trig.entry_price,
                                                    outcome.exit_at,
                                                    outcome.exit_price,
                                                    outcome.exit_reason,
                                                    outcome.return_pct,
                                                    outcome.holding_hours,
                                                    outcome.mfe_pct,
                                                    outcome.mae_pct,
                                                ],
                                            )
                                            closed_reports += 1
                                            cooldown_until = outcome.exit_at
                                        else:
                                            open_signals += 1
                                            cooldown_until = _to_datetime(ind.iloc[-1]["date"])

                                        active_setup = None
                                        continue

                            if active_setup is None:
                                cand = strat.detect_setup(ticker, window_df, meta)
                                if cand is not None:
                                    active_setup = cand

                        # Persist any setup still active at the end of history
                        if active_setup is not None and _to_datetime(ind.iloc[-1]["date"]) <= active_setup.expires_at:
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO setup_candidates (
                                    setup_id, ticker, strategy_id, strategy_version, detected_at,
                                    expires_at, status, setup_metrics_json, setup_rationale
                                ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?)
                                """,
                                [
                                    active_setup.setup_id,
                                    ticker,
                                    strat.strategy_id,
                                    strat.version,
                                    active_setup.detected_at,
                                    active_setup.expires_at,
                                    json.dumps(active_setup.metrics),
                                    active_setup.rationale,
                                ],
                            )
                            active_setups_count += 1
        finally:
            mem.close()

    stats = BackfillStats(len(tickers), closed_reports, open_signals, active_setups_count)
    log.info("Historical backfill complete: %s", stats)
    return stats


def summarize_kpis(cfg: AppConfig) -> pd.DataFrame:
    """Compute strategy & rank KPI summary over after_action_reports."""
    with connect_db(cfg.paths.duckdb_path, read_only=True) as conn:
        df = conn.execute("SELECT * FROM after_action_reports").df()
    if df.empty:
        return pd.DataFrame(
            columns=[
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
        )

    rows = []
    for (strat, rank), grp in df.groupby(["strategy_id", "rank"], sort=True):
        rets = grp["return_pct"].astype(float)
        wins = rets[rets > 0]
        losses = rets[rets < 0]
        gross_win = float(wins.sum())
        gross_loss = abs(float(losses.sum()))
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
        rows.append(
            {
                "strategy_id": strat,
                "rank": rank,
                "trades": int(len(grp)),
                "win_rate_pct": round(float((rets > 0).mean() * 100.0), 1),
                "avg_return_pct": round(float(rets.mean()), 2),
                "median_return_pct": round(float(rets.median()), 2),
                "avg_mfe_pct": round(float(grp["mfe_pct"].mean()), 2),
                "avg_mae_pct": round(float(grp["mae_pct"].mean()), 2),
                "profit_factor": pf,
                "avg_hold_days": round(float(grp["holding_hours"].mean() / 24.0), 1),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Prefill historical After-Action Reports and print KPIs.")
    p.add_argument("--lookback-days", type=int, default=500, help="Trading days to walk back.")
    args = p.parse_args()
    cfg = load_config()
    stats = run_historical_backfill(cfg, lookback_days=args.lookback_days)
    print(stats)
    kpis = summarize_kpis(cfg)
    if not kpis.empty:
        print("\nStrategy KPIs:")
        print(kpis.to_string(index=False))
    else:
        print("\nNo closed after-action reports generated.")


if __name__ == "__main__":
    main()
