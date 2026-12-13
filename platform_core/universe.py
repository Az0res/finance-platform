"""Stage 1: Universe filtering over curated Parquet via DuckDB.

Targets micro-, small-, and mid-cap stocks across US + EU while enforcing
minimum price, median dollar volume, history length, and freshness.
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

import duckdb
import pandas as pd

from platform_core.config import AppConfig, load_config


def get_eligible_universe(
    cfg: AppConfig,
    as_of_date: date | None = None,
) -> pd.DataFrame:
    """Return eligible tickers and summary stats passing Stage 1 filters."""
    meta_path = cfg.paths.meta_parquet
    if not cfg.paths.has_daily_data() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Curated parquet files missing in {cfg.paths.curated_dir}. Run `python -m platform_core.ingest` first."
        )
    daily_glob = cfg.paths.daily_parquet_glob

    u = cfg.universe
    markets = list(u.get("markets", ["US", "Euronext", "London", "Xetra"]))
    max_market_cap = float(u.get("max_market_cap", 10_000_000_000))
    include_missing_mc = bool(u.get("include_missing_market_cap", True))
    min_price = float(u.get("min_price", 1.0))
    min_med_dvol = float(u.get("min_median_dollar_volume_20d", 250_000))
    min_history = int(u.get("min_history_days", 60))
    max_stale_days = int(u.get("max_stale_days", 10))

    with duckdb.connect(":memory:") as conn:
        if as_of_date is None:
            max_dt = conn.execute(
                f"SELECT MAX(date)::DATE FROM read_parquet('{daily_glob}')"
            ).fetchone()[0]
            if max_dt is None:
                return pd.DataFrame()
            ref_date = max_dt
        else:
            ref_date = as_of_date

        min_latest_date = ref_date - timedelta(days=max_stale_days)
        market_placeholders = ", ".join(f"'{m}'" for m in markets)
        mc_clause = (
            f"(m.market_cap IS NULL OR m.market_cap <= {max_market_cap})"
            if include_missing_mc
            else f"(m.market_cap IS NOT NULL AND m.market_cap <= {max_market_cap})"
        )

        sql = f"""
        WITH scoped AS (
            SELECT
                date::DATE AS date,
                ticker,
                market,
                currency,
                close,
                volume,
                dollar_volume,
                ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) AS rn
            FROM read_parquet('{daily_glob}')
            WHERE date::DATE <= DATE '{ref_date.isoformat()}'
        ),
        stats AS (
            SELECT
                ticker,
                ANY_VALUE(market) AS market,
                ANY_VALUE(currency) AS currency,
                COUNT(*) AS history_days,
                MAX(date) AS latest_date,
                MAX(CASE WHEN rn = 1 THEN close END) AS latest_close,
                MAX(CASE WHEN rn = 1 THEN volume END) AS latest_volume,
                MEDIAN(CASE WHEN rn <= 20 THEN dollar_volume END) AS median_dollar_vol_20d
            FROM scoped
            GROUP BY ticker
        )
        SELECT
            s.ticker,
            COALESCE(m.name, s.ticker) AS name,
            COALESCE(NULLIF(m.market, ''), s.market) AS market,
            m.exchange,
            s.currency,
            s.latest_date,
            s.latest_close,
            s.latest_volume,
            s.median_dollar_vol_20d,
            s.history_days,
            m.market_cap,
            m.market_cap_tier,
            m.float_shares,
            m.short_percent_of_float,
            m.sector,
            m.industry
        FROM stats s
        LEFT JOIN read_parquet('{meta_path}') m ON s.ticker = m.ticker
        WHERE COALESCE(NULLIF(m.market, ''), s.market) IN ({market_placeholders})
          AND {mc_clause}
          AND s.latest_close >= {min_price}
          AND s.median_dollar_vol_20d >= {min_med_dvol}
          AND s.history_days >= {min_history}
          AND s.latest_date >= DATE '{min_latest_date.isoformat()}'
        ORDER BY s.ticker
        """
        return conn.execute(sql).df()


def get_meme_ignition_universe(
    cfg: AppConfig,
    as_of_date: date | None = None,
    wake_lookback_days: int = 15,
) -> pd.DataFrame:
    """Return micro/small-cap tickers (<= $2B, price >= $0.50) that had at least one
    high-liquidity wake-up bar (volume >= 500k and dollar_volume >= $2M) within
    `wake_lookback_days`, allowing dormant pre-spike stocks excluded by Stage 1.
    """
    meta_path = cfg.paths.meta_parquet
    if not cfg.paths.has_daily_data() or not meta_path.is_file():
        return pd.DataFrame()
    daily_glob = cfg.paths.daily_parquet_glob

    u = cfg.universe
    markets = list(u.get("markets", ["US", "Euronext", "London", "Xetra"]))
    max_stale_days = int(u.get("max_stale_days", 10))

    with duckdb.connect(":memory:") as conn:
        if as_of_date is None:
            max_dt = conn.execute(
                f"SELECT MAX(date)::DATE FROM read_parquet('{daily_glob}')"
            ).fetchone()[0]
            if max_dt is None:
                return pd.DataFrame()
            ref_date = max_dt
        else:
            ref_date = as_of_date

        min_latest_date = ref_date - timedelta(days=max_stale_days)
        wake_start_date = ref_date - timedelta(days=int(wake_lookback_days * 1.5) + 5)
        market_placeholders = ", ".join(f"'{m}'" for m in markets)

        sql = f"""
        WITH scoped AS (
            SELECT
                date::DATE AS date,
                ticker,
                market,
                currency,
                close,
                volume,
                dollar_volume,
                ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) AS rn
            FROM read_parquet('{daily_glob}')
            WHERE date::DATE <= DATE '{ref_date.isoformat()}'
        ),
        stats AS (
            SELECT
                ticker,
                ANY_VALUE(market) AS market,
                ANY_VALUE(currency) AS currency,
                COUNT(*) AS history_days,
                MAX(date) AS latest_date,
                MAX(CASE WHEN rn = 1 THEN close END) AS latest_close,
                MAX(CASE WHEN rn = 1 THEN volume END) AS latest_volume,
                MEDIAN(CASE WHEN rn <= 20 THEN dollar_volume END) AS median_dollar_vol_20d,
                MAX(CASE WHEN date >= DATE '{wake_start_date.isoformat()}' AND volume >= 500000 AND dollar_volume >= 2000000 THEN 1 ELSE 0 END) AS has_wakeup
            FROM scoped
            GROUP BY ticker
        )
        SELECT
            s.ticker,
            COALESCE(m.name, s.ticker) AS name,
            COALESCE(NULLIF(m.market, ''), s.market) AS market,
            m.exchange,
            s.currency,
            s.latest_date,
            s.latest_close,
            s.latest_volume,
            s.median_dollar_vol_20d,
            s.history_days,
            m.market_cap,
            m.market_cap_tier,
            m.float_shares,
            m.short_percent_of_float,
            m.sector,
            m.industry
        FROM stats s
        LEFT JOIN read_parquet('{meta_path}') m ON s.ticker = m.ticker
        WHERE COALESCE(NULLIF(m.market, ''), s.market) IN ({market_placeholders})
          AND (m.market_cap IS NULL OR m.market_cap <= 2000000000)
          AND s.latest_close >= 0.50
          AND s.history_days >= 30
          AND s.latest_date >= DATE '{min_latest_date.isoformat()}'
          AND s.has_wakeup = 1
        ORDER BY s.ticker
        """
        return conn.execute(sql).df()


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect Stage 1 eligible universe.")
    p.parse_args()
    cfg = load_config()
    df = get_eligible_universe(cfg)
    print(f"Eligible universe: {len(df)} tickers")
    if not df.empty:
        print(df[["ticker", "market", "currency", "market_cap_tier", "latest_close", "median_dollar_vol_20d"]].to_string(index=False))


if __name__ == "__main__":
    main()
