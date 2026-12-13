"""Two-stage daily signal engine: Stage 1 Universe -> Stage 2 Setups -> Stage 3 Triggers -> Exits."""
from __future__ import annotations

import argparse
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import duckdb
import pandas as pd

from platform_core.config import AppConfig, load_config
from platform_core.db import connect_db
from platform_core.exits import build_exit_plan, update_open_signals
from platform_core.indicators import compute_all_indicators
from platform_core.strategies.base import SetupCandidate, make_signal_id, score_and_rank
from platform_core.strategies.registry import get_enabled_strategies
from platform_core.universe import get_eligible_universe, get_meme_ignition_universe

log = logging.getLogger("platform.engine")


@dataclass(frozen=True)
class ScanStats:
    run_id: str
    tickers_checked: int
    new_setups: int
    new_triggers: int
    exits_closed: int


def _to_datetime(val: Any) -> datetime:
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.to_pydatetime()


def _load_active_setups(conn: duckdb.DuckDBPyConnection) -> dict[tuple[str, str], SetupCandidate]:
    rows = conn.execute(
        """
        SELECT setup_id, ticker, strategy_id, strategy_version, detected_at, expires_at,
               setup_metrics_json, setup_rationale
        FROM setup_candidates
        WHERE status = 'active'
        """
    ).fetchall()
    active: dict[tuple[str, str], SetupCandidate] = {}
    for r in rows:
        setup = SetupCandidate(
            setup_id=r[0],
            ticker=r[1],
            strategy_id=r[2],
            strategy_version=r[3],
            detected_at=_to_datetime(r[4]),
            expires_at=_to_datetime(r[5]),
            metrics=json.loads(r[6]) if r[6] else {},
            rationale=r[7] or "",
        )
        active[(setup.ticker, setup.strategy_id)] = setup
    return active


def _save_setup(conn: duckdb.DuckDBPyConnection, setup: SetupCandidate, status: str = "active") -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO setup_candidates (
            setup_id, ticker, strategy_id, strategy_version, detected_at, expires_at,
            status, setup_metrics_json, setup_rationale
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            setup.setup_id,
            setup.ticker,
            setup.strategy_id,
            setup.strategy_version,
            setup.detected_at,
            setup.expires_at,
            status,
            json.dumps(setup.metrics),
            setup.rationale,
        ],
    )


def run_daily_scan(cfg: AppConfig, as_of_date: date | None = None) -> ScanStats:
    """Run Stage 1 -> Stage 2 -> Stage 3 -> Exit updates on curated daily bars."""
    run_id = uuid.uuid4().hex[:12]
    started_at = datetime.now(timezone.utc).replace(tzinfo=None)

    with connect_db(cfg.paths.duckdb_path) as conn:
        conn.execute(
            """
            INSERT INTO poll_runs (run_id, kind, started_at, status)
            VALUES (?, 'daily_batch', ?, 'running')
            """,
            [run_id, started_at],
        )

    try:
        strategies = get_enabled_strategies(cfg)
        std_strats = [s for s in strategies if s.universe_mode == "standard"]
        meme_strats = [s for s in strategies if s.universe_mode == "meme_ignition"]

        std_df = get_eligible_universe(cfg, as_of_date=as_of_date) if std_strats else pd.DataFrame()
        meme_df = (
            get_meme_ignition_universe(cfg, as_of_date=as_of_date, wake_lookback_days=15)
            if meme_strats
            else pd.DataFrame()
        )
        std_tickers = set(std_df["ticker"].tolist()) if not std_df.empty else set()
        meme_tickers = set(meme_df["ticker"].tolist()) if not meme_df.empty else set()

        combined_frames = [d for d in (std_df, meme_df) if not d.empty]
        if not combined_frames or not strategies:
            finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
            with connect_db(cfg.paths.duckdb_path) as conn:
                conn.execute(
                    "UPDATE poll_runs SET finished_at=?, status='ok' WHERE run_id=?",
                    [finished_at, run_id],
                )
            return ScanStats(run_id, 0, 0, 0, 0)

        eligible = pd.concat(combined_frames, ignore_index=True).drop_duplicates(subset=["ticker"], keep="first")
        meta_map = eligible.set_index("ticker").to_dict("index")
        tickers = eligible["ticker"].tolist()
        date_clause = f"AND date::DATE <= DATE '{as_of_date.isoformat()}'" if as_of_date else ""
        batch_size = max(50, int(cfg.ingest.get("scan_batch_size", 400)))
        daily_glob = cfg.paths.daily_parquet_glob

        new_setups = 0
        new_triggers = 0

        with connect_db(cfg.paths.duckdb_path) as conn:
            active_setups = _load_active_setups(conn)
            open_pairs = {
                (r[0], r[1])
                for r in conn.execute(
                    "SELECT ticker, strategy_id FROM triggered_signals WHERE status = 'open'"
                ).fetchall()
            }

            mem = duckdb.connect(":memory:")
            try:
                for start in range(0, len(tickers), batch_size):
                    batch_tickers = tickers[start : start + batch_size]
                    placeholders = ", ".join(f"'{t}'" for t in batch_tickers)
                    bars_batch = mem.execute(
                        f"""
                        SELECT * FROM read_parquet('{daily_glob}')
                        WHERE ticker IN ({placeholders}) {date_clause}
                        ORDER BY ticker, date
                        """
                    ).df()

                    for ticker, grp in bars_batch.groupby("ticker", sort=False):
                        t_df = grp.sort_values("date").reset_index(drop=True)
                        if len(t_df) < 30:
                            continue
                        ind = compute_all_indicators(t_df, cfg.indicators)
                        last = ind.iloc[-1]
                        bar_dt = _to_datetime(last["date"])
                        meta = meta_map.get(ticker, {})

                        for strat in strategies:
                            if strat.universe_mode == "standard" and ticker not in std_tickers:
                                continue
                            if strat.universe_mode == "meme_ignition" and ticker not in meme_tickers:
                                continue
                            key = (ticker, strat.strategy_id)
                            setup = active_setups.get(key)

                            # Bootstrap: if no active setup was stored yet, look back up to 3 prior bars
                            # so a first-ever scan doesn't miss a setup that armed yesterday and triggered today.
                            min_hist = 30 if strat.universe_mode == "meme_ignition" else 60
                            if setup is None and key not in open_pairs:
                                for lookback in range(1, min(4, max(1, len(ind) - min_hist))):
                                    prior_slice = ind.iloc[:-lookback]
                                    boot = strat.detect_setup(ticker, prior_slice, meta)
                                    if boot is not None and bar_dt <= boot.expires_at:
                                        setup = boot
                                        _save_setup(conn, setup, status="active")
                                        active_setups[key] = setup
                                        new_setups += 1
                                        break

                            # Stage 3: check active setup for invalidation / expiry / trigger
                            if setup is not None:
                                if bar_dt > setup.expires_at:
                                    conn.execute(
                                        "UPDATE setup_candidates SET status = 'expired' WHERE setup_id = ?",
                                        [setup.setup_id],
                                    )
                                    active_setups.pop(key, None)
                                    setup = None
                                elif strat.is_invalidated(setup, last):
                                    conn.execute(
                                        "UPDATE setup_candidates SET status = 'invalidated' WHERE setup_id = ?",
                                        [setup.setup_id],
                                    )
                                    active_setups.pop(key, None)
                                    setup = None
                                elif key not in open_pairs:
                                    trig = strat.check_trigger(setup, ind, meta)
                                    if trig is not None:
                                        rank_info = score_and_rank(last, meta, trig.metrics)
                                        signal_id = make_signal_id(ticker, strat.strategy_id, trig.triggered_at)
                                        exit_plan = build_exit_plan(
                                            trig.entry_price,
                                            last.get("atr_14"),
                                            cfg.exit_config_for(strat.strategy_id),
                                        )
                                        conn.execute(
                                            """
                                            INSERT OR REPLACE INTO triggered_signals (
                                                signal_id, setup_id, ticker, strategy_id, strategy_version,
                                                triggered_at, trigger_type, trigger_source, rank, score,
                                                entry_price, setup_rationale, trigger_rationale,
                                                rank_rationale, exit_plan_json, status
                                            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'daily', ?, ?, ?, ?, ?, ?, ?, 'open')
                                            """,
                                            [
                                                signal_id,
                                                setup.setup_id,
                                                ticker,
                                                strat.strategy_id,
                                                strat.version,
                                                trig.triggered_at,
                                                trig.trigger_type,
                                                rank_info.rank,
                                                rank_info.score,
                                                trig.entry_price,
                                                setup.rationale,
                                                trig.rationale,
                                                rank_info.rationale,
                                                json.dumps(exit_plan),
                                            ],
                                        )
                                        conn.execute(
                                            "UPDATE setup_candidates SET status = 'triggered' WHERE setup_id = ?",
                                            [setup.setup_id],
                                        )
                                        active_setups.pop(key, None)
                                        open_pairs.add(key)
                                        new_triggers += 1
                                        continue

                            # Stage 2: detect new latent setup on today's bar if none is active
                            if setup is None and key not in open_pairs:
                                candidate = strat.detect_setup(ticker, ind, meta)
                                if candidate is not None:
                                    _save_setup(conn, candidate, status="active")
                                    active_setups[key] = candidate
                                    new_setups += 1
            finally:
                mem.close()

        exits_closed = update_open_signals(cfg)
        finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        with connect_db(cfg.paths.duckdb_path) as conn:
            conn.execute(
                """
                UPDATE poll_runs
                SET finished_at=?, tickers_checked=?, new_setups=?, new_triggers=?,
                    exits_closed=?, status='ok'
                WHERE run_id=?
                """,
                [finished_at, len(tickers), new_setups, new_triggers, exits_closed, run_id],
            )

        stats = ScanStats(run_id, len(tickers), new_setups, new_triggers, exits_closed)
        log.info("Daily scan complete: %s", stats)
        return stats

    except Exception as exc:
        finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        with connect_db(cfg.paths.duckdb_path) as conn:
            conn.execute(
                "UPDATE poll_runs SET finished_at=?, status='error', error_msg=? WHERE run_id=?",
                [finished_at, str(exc), run_id],
            )
        raise


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Run daily two-stage signal engine scan.")
    p.add_argument("--as-of", type=str, default=None, help="Optional YYYY-MM-DD cutoff date.")
    args = p.parse_args()
    cfg = load_config()
    as_of = date.fromisoformat(args.as_of) if args.as_of else None
    stats = run_daily_scan(cfg, as_of_date=as_of)
    print(stats)


if __name__ == "__main__":
    main()
