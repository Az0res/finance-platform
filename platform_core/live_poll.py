"""Lightweight 15-minute intraday trigger poller for active Stage 2 setups.

Only fetches Yahoo 5m bars for the small set of currently active `setup_candidates`
(~10-50 tickers) so polling stays fast, gentle on Yahoo rate limits, and lightweight
on a 4 GB Raspberry Pi.
"""
from __future__ import annotations

import argparse
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import duckdb
import pandas as pd

from platform_core.config import AppConfig, load_config
from platform_core.db import connect_db
from platform_core.exits import build_exit_plan
from platform_core.indicators import compute_all_indicators
from platform_core.strategies.base import SetupCandidate, make_signal_id, score_and_rank
from platform_core.strategies.registry import get_strategy

log = logging.getLogger("platform.live_poll")


@dataclass(frozen=True)
class PollStats:
    run_id: str
    setups_checked: int
    new_triggers: int
    invalidated: int
    expired: int


IntradayFetcher = Callable[[list[str]], dict[str, dict[str, Any]]]


def _to_datetime(val: Any) -> datetime:
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.to_pydatetime()


def fetch_latest_5m_bars_yahoo(tickers: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch latest 5m intraday bar + intraday projected RVOL for a small ticker list."""
    if not tickers:
        return {}
    import yfinance as yf

    results: dict[str, dict[str, Any]] = {}
    for ticker in tickers:
        try:
            hist = yf.Ticker(ticker).history(period="5d", interval="5m", auto_adjust=False)
            if hist is None or hist.empty:
                continue
            hist = hist.dropna(subset=["Close"])
            if hist.empty:
                continue
            last_ts = hist.index[-1]
            today_mask = hist.index.date == last_ts.date()
            today_bars = hist[today_mask]
            cum_vol_today = float(today_bars["Volume"].sum())
            # Estimate intraday RVOL vs prior days' same-point cumulative volume
            prior_days = hist[~today_mask]
            n_today = len(today_bars)
            prior_vols = []
            if not prior_days.empty:
                for _, grp in prior_days.groupby(prior_days.index.date):
                    prior_vols.append(float(grp["Volume"].iloc[:n_today].sum()))
            avg_prior = sum(prior_vols) / len(prior_vols) if prior_vols else 0.0
            rvol = (cum_vol_today / avg_prior) if avg_prior > 0 else 1.0

            results[ticker] = {
                "timestamp": _to_datetime(last_ts),
                "open": float(today_bars["Open"].iloc[0]),
                "high": float(today_bars["High"].max()),
                "low": float(today_bars["Low"].min()),
                "close": float(today_bars["Close"].iloc[-1]),
                "volume": cum_vol_today,
                "rvol": round(rvol, 3),
            }
        except Exception as exc:
            log.warning("5m fetch failed for %s: %s", ticker, exc)
    return results


def run_intraday_poll(
    cfg: AppConfig,
    fetcher: IntradayFetcher | None = None,
    now_utc: datetime | None = None,
) -> PollStats:
    """Poll active Stage 2 setups for live pullback/breakout triggers."""
    run_id = uuid.uuid4().hex[:12]
    started_at = now_utc or datetime.now(timezone.utc).replace(tzinfo=None)
    fetch_fn = fetcher or fetch_latest_5m_bars_yahoo

    with connect_db(cfg.paths.duckdb_path) as conn:
        conn.execute(
            """
            INSERT INTO poll_runs (run_id, kind, started_at, status)
            VALUES (?, 'intraday_poll', ?, 'running')
            """,
            [run_id, started_at],
        )

    try:
        with connect_db(cfg.paths.duckdb_path, read_only=True) as conn:
            setup_rows = conn.execute(
                """
                SELECT setup_id, ticker, strategy_id, strategy_version, detected_at,
                       expires_at, setup_metrics_json, setup_rationale
                FROM setup_candidates
                WHERE status = 'active'
                """
            ).fetchall()
            open_pairs = {
                (r[0], r[1])
                for r in conn.execute(
                    "SELECT ticker, strategy_id FROM triggered_signals WHERE status = 'open'"
                ).fetchall()
            }

        if not setup_rows:
            finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
            with connect_db(cfg.paths.duckdb_path) as conn:
                conn.execute(
                    "UPDATE poll_runs SET finished_at=?, tickers_checked=0, status='ok' WHERE run_id=?",
                    [finished_at, run_id],
                )
            return PollStats(run_id, 0, 0, 0, 0)

        setups = [
            SetupCandidate(
                setup_id=r[0],
                ticker=r[1],
                strategy_id=r[2],
                strategy_version=r[3],
                detected_at=_to_datetime(r[4]),
                expires_at=_to_datetime(r[5]),
                metrics=json.loads(r[6]) if r[6] else {},
                rationale=r[7] or "",
            )
            for r in setup_rows
        ]
        # Bound live Yahoo 5m requests per 15-min poll to avoid rate limits.
        # Prioritize time-sensitive Day-2 meme_ignition_breakout setups first, then newest setups.
        max_poll = int(cfg.schedule.get("max_poll_tickers", 40))
        setups.sort(
            key=lambda s: (0 if s.strategy_id == "meme_ignition_breakout" else 1, -s.detected_at.timestamp()),
        )
        tickers: list[str] = []
        seen: set[str] = set()
        for s in setups:
            if s.ticker not in seen:
                seen.add(s.ticker)
                tickers.append(s.ticker)
            if max_poll > 0 and len(tickers) >= max_poll:
                break
        if len(seen) < len({s.ticker for s in setups}):
            log.info(
                "Capping live 5m poll to %d most recent active tickers (out of %d active setups)",
                len(tickers),
                len(setups),
            )
        setups = [s for s in setups if s.ticker in seen]
        live_bars = fetch_fn(tickers)

        # Load curated daily bars + meta ONLY for active setup tickers
        placeholders = ", ".join(f"'{t}'" for t in tickers)
        mem = duckdb.connect(":memory:")
        bars_all = mem.execute(
            f"""
            SELECT * FROM read_parquet('{cfg.paths.daily_parquet_glob}')
            WHERE ticker IN ({placeholders})
            ORDER BY ticker, date
            """
        ).df()
        meta_df = mem.execute(
            f"SELECT * FROM read_parquet('{cfg.paths.meta_parquet}') WHERE ticker IN ({placeholders})"
        ).df()
        mem.close()
        meta_map = meta_df.set_index("ticker").to_dict("index") if not meta_df.empty else {}

        ind_cache: dict[str, pd.DataFrame] = {}
        for ticker, grp in bars_all.groupby("ticker", sort=False):
            ind_cache[ticker] = compute_all_indicators(
                grp.sort_values("date").reset_index(drop=True), cfg.indicators
            )

        new_triggers = 0
        invalidated = 0
        expired = 0

        with connect_db(cfg.paths.duckdb_path) as conn:
            for setup in setups:
                if started_at > setup.expires_at:
                    conn.execute(
                        "UPDATE setup_candidates SET status = 'expired' WHERE setup_id = ?",
                        [setup.setup_id],
                    )
                    expired += 1
                    continue

                raw_bar = live_bars.get(setup.ticker)
                ind_df = ind_cache.get(setup.ticker)
                if raw_bar is None or ind_df is None or ind_df.empty:
                    continue

                meta = meta_map.get(setup.ticker, {})
                divisor = float(meta.get("price_divisor", 1.0) or 1.0)
                norm_bar = {
                    "timestamp": _to_datetime(raw_bar["timestamp"]),
                    "open": float(raw_bar["open"]) / divisor,
                    "high": float(raw_bar["high"]) / divisor,
                    "low": float(raw_bar["low"]) / divisor,
                    "close": float(raw_bar["close"]) / divisor,
                    "volume": float(raw_bar.get("volume", 0.0) or 0.0),
                    "rvol": float(raw_bar.get("rvol", 1.0) or 1.0),
                }

                strat = get_strategy(setup.strategy_id)
                synth_series = ind_df.iloc[-1].copy()
                synth_series["open"] = norm_bar["open"]
                synth_series["high"] = norm_bar["high"]
                synth_series["low"] = norm_bar["low"]
                synth_series["close"] = norm_bar["close"]
                synth_series["rvol"] = norm_bar["rvol"]

                if strat.is_invalidated(setup, synth_series):
                    conn.execute(
                        "UPDATE setup_candidates SET status = 'invalidated' WHERE setup_id = ?",
                        [setup.setup_id],
                    )
                    invalidated += 1
                    continue

                key = (setup.ticker, setup.strategy_id)
                if key in open_pairs:
                    continue

                trig = strat.check_trigger(setup, ind_df, meta, intraday_bar=norm_bar)
                if trig is not None:
                    rank_info = score_and_rank(synth_series, meta, trig.metrics)
                    signal_id = make_signal_id(setup.ticker, strat.strategy_id, trig.triggered_at)
                    exit_plan = build_exit_plan(
                        trig.entry_price,
                        ind_df.iloc[-1].get("atr_14"),
                        cfg.exit_config_for(strat.strategy_id),
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO triggered_signals (
                            signal_id, setup_id, ticker, strategy_id, strategy_version,
                            triggered_at, trigger_type, trigger_source, rank, score,
                            entry_price, setup_rationale, trigger_rationale,
                            rank_rationale, exit_plan_json, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'intraday_poll', ?, ?, ?, ?, ?, ?, ?, 'open')
                        """,
                        [
                            signal_id,
                            setup.setup_id,
                            setup.ticker,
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
                    open_pairs.add(key)
                    new_triggers += 1

            finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
            conn.execute(
                """
                UPDATE poll_runs
                SET finished_at=?, tickers_checked=?, new_triggers=?, status='ok'
                WHERE run_id=?
                """,
                [finished_at, len(tickers), new_triggers, run_id],
            )

        stats = PollStats(run_id, len(setups), new_triggers, invalidated, expired)
        log.info("Intraday poll complete: %s", stats)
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
    p = argparse.ArgumentParser(description="Poll active latent setups for intraday triggers.")
    p.parse_args()
    cfg = load_config()
    print(run_intraday_poll(cfg))


if __name__ == "__main__":
    main()
