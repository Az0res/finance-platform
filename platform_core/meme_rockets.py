"""Identify clean historical >= +100% meme/momentum rockets in curated daily data.

Filters out Yahoo Finance unadjusted reverse-split and pence-to-pounds glitches
so the `🚀 Meme Rockets` tag and archive highlight genuine tradable multi-day spikes
(e.g. ROLR, VCIG, CAST, BNAI, BYND, STAK, VOR, EDSA).
"""
from __future__ import annotations

import argparse
import logging
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from platform_core.config import AppConfig, load_config

log = logging.getLogger("platform.meme_rockets")


def _atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, tmp_path, compression="snappy")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def build_meme_rockets_catalog(
    cfg: AppConfig,
    lookback_days: int = 730,
    min_gain_pct: float = 100.0,
) -> pd.DataFrame:
    """Scan curated daily bars for clean >= +100% 15-trading-day runs and write meme_rockets.parquet."""
    if not cfg.paths.has_daily_data() or not cfg.paths.meta_parquet.is_file():
        return pd.DataFrame()

    daily_glob = cfg.paths.daily_parquet_glob
    meta_pq = str(cfg.paths.meta_parquet)

    with duckdb.connect(":memory:") as mem:
        max_dt = mem.execute(f"SELECT MAX(date)::DATE FROM read_parquet('{daily_glob}')").fetchone()[0]
        if max_dt is None:
            return pd.DataFrame()
        start_dt = max_dt - timedelta(days=lookback_days)

        sql = f"""
        WITH s1 AS (
            SELECT
                ticker,
                market,
                currency,
                date::DATE AS dt,
                close,
                high,
                volume,
                dollar_volume,
                LAG(close) OVER (PARTITION BY ticker ORDER BY date) AS prev_c,
                AVG(volume) OVER (PARTITION BY ticker ORDER BY date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS avg_v20
            FROM read_parquet('{daily_glob}')
            WHERE date::DATE >= DATE '{start_dt.isoformat()}' AND close > 0 AND volume > 0
        ),
        s2 AS (
            SELECT
                *,
                (close / NULLIF(prev_c, 0) - 1.0) AS day_ret,
                (volume / NULLIF(avg_v20, 0)) AS rvol,
                MIN(close) OVER (PARTITION BY ticker ORDER BY dt ROWS BETWEEN 15 PRECEDING AND 1 PRECEDING) AS min_c15,
                MAX(close / NULLIF(prev_c, 0) - 1.0) OVER (PARTITION BY ticker ORDER BY dt ROWS BETWEEN 15 PRECEDING AND CURRENT ROW) AS max_1d_ret_15,
                MAX(volume) OVER (PARTITION BY ticker ORDER BY dt ROWS BETWEEN 15 PRECEDING AND CURRENT ROW) AS max_vol_15,
                MAX(dollar_volume) OVER (PARTITION BY ticker ORDER BY dt ROWS BETWEEN 15 PRECEDING AND CURRENT ROW) AS max_dvol_15,
                MAX(volume / NULLIF(avg_v20, 0)) OVER (PARTITION BY ticker ORDER BY dt ROWS BETWEEN 15 PRECEDING AND CURRENT ROW) AS peak_rvol_15
            FROM s1
        ),
        clean_runs AS (
            SELECT
                ticker,
                ANY_VALUE(market) AS market,
                ANY_VALUE(currency) AS currency,
                MAX((high / min_c15 - 1.0) * 100.0) AS peak_15d_gain_pct,
                ARG_MAX(dt, high / min_c15) AS peak_date,
                ARG_MAX(min_c15, high / min_c15) AS start_price,
                ARG_MAX(high, high / min_c15) AS peak_price,
                ARG_MAX(peak_rvol_15, high / min_c15) AS peak_rvol,
                ARG_MAX(max_dvol_15, high / min_c15) AS peak_dollar_vol
            FROM s2
            WHERE min_c15 >= 0.30
              AND (high / min_c15 - 1.0) * 100.0 >= {min_gain_pct}
              AND (high / min_c15 - 1.0) * 100.0 <= 2500.0
              -- Glitch guards: real tradable meme runs have big liquidity and no 100x overnight split artifact
              AND COALESCE(max_1d_ret_15, 0) <= 3.0
              AND max_vol_15 >= 500000
              AND max_dvol_15 >= 2000000
            GROUP BY ticker
        )
        SELECT
            r.ticker,
            COALESCE(m.name, m.short_name, r.ticker) AS name,
            COALESCE(NULLIF(m.market, ''), r.market) AS market,
            r.currency,
            r.peak_date,
            ROUND(r.start_price, 3) AS start_price,
            ROUND(r.peak_price, 3) AS peak_price,
            ROUND(r.peak_15d_gain_pct, 1) AS peak_15d_gain_pct,
            ROUND(r.peak_rvol, 1) AS peak_rvol,
            ROUND(r.peak_dollar_vol, 0) AS peak_dollar_vol,
            m.market_cap,
            m.market_cap_tier,
            m.float_shares,
            m.short_percent_of_float,
            m.sector
        FROM clean_runs r
        LEFT JOIN read_parquet('{meta_pq}') m ON r.ticker = m.ticker
        ORDER BY r.peak_15d_gain_pct DESC
        """
        df = mem.execute(sql).df()

    _atomic_write_parquet(df, cfg.paths.meme_rockets_parquet)
    log.info("Wrote meme_rockets.parquet (%d clean >= +%.0f%% historical rockets)", len(df), min_gain_pct)
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Build historical >= +100% Meme Rockets catalog.")
    p.add_argument("--lookback-days", type=int, default=730)
    p.add_argument("--min-gain-pct", type=float, default=100.0)
    args = p.parse_args()
    cfg = load_config()
    df = build_meme_rockets_catalog(cfg, lookback_days=args.lookback_days, min_gain_pct=args.min_gain_pct)
    print(f"Found {len(df)} clean historical meme rockets.")
    if not df.empty:
        print(df.head(15)[["ticker", "market", "peak_date", "start_price", "peak_price", "peak_15d_gain_pct", "peak_rvol", "market_cap_tier"]].to_string(index=False))


if __name__ == "__main__":
    main()
