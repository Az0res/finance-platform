"""Read-only DuckDB and Parquet data-access helpers for the Streamlit Web UI."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from platform_core.config import AppConfig
from platform_core.db import connect_db, init_db
from platform_core.indicators import compute_all_indicators


def ensure_ready(cfg: AppConfig) -> None:
    init_db(cfg.paths.duckdb_path)


def load_triggered_signals(cfg: AppConfig, status: str | None = "open") -> pd.DataFrame:
    ensure_ready(cfg)
    where = "WHERE ts.status = ?" if status else ""
    params = [status] if status else []
    with connect_db(cfg.paths.duckdb_path, read_only=True) as conn:
        df = conn.execute(
            f"""
            SELECT
                ts.*,
                sc.detected_at AS setup_at
            FROM triggered_signals ts
            LEFT JOIN setup_candidates sc ON ts.setup_id = sc.setup_id
            {where}
            ORDER BY
                CASE ts.rank WHEN 'strong' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END,
                ts.score DESC,
                ts.triggered_at DESC
            """,
            params,
        ).df()
    if df.empty or not cfg.paths.meta_parquet.is_file():
        return df
    meta = load_ticker_meta(cfg)[["ticker", "name", "market", "currency", "market_cap_tier", "short_percent_of_float"]]
    return df.merge(meta, on="ticker", how="left")


def load_signal_by_id(cfg: AppConfig, signal_id: str) -> dict[str, Any] | None:
    df = load_triggered_signals(cfg, status=None)
    if df.empty:
        return None
    sub = df[df["signal_id"] == signal_id]
    if sub.empty:
        return None
    return sub.iloc[0].to_dict()


def load_after_action_reports(cfg: AppConfig) -> pd.DataFrame:
    ensure_ready(cfg)
    with connect_db(cfg.paths.duckdb_path, read_only=True) as conn:
        df = conn.execute(
            "SELECT * FROM after_action_reports ORDER BY exit_at DESC"
        ).df()
    return df


def load_active_setups(cfg: AppConfig) -> pd.DataFrame:
    ensure_ready(cfg)
    with connect_db(cfg.paths.duckdb_path, read_only=True) as conn:
        df = conn.execute(
            "SELECT * FROM setup_candidates WHERE status = 'active' ORDER BY detected_at DESC"
        ).df()
    if df.empty or not cfg.paths.meta_parquet.is_file():
        return df
    meta = load_ticker_meta(cfg)[["ticker", "name", "market", "market_cap_tier", "short_percent_of_float"]]
    return df.merge(meta, on="ticker", how="left")


def load_sentiment_history(cfg: AppConfig, ticker: str | None = None) -> pd.DataFrame:
    ensure_ready(cfg)
    where = "WHERE ticker = ?" if ticker else ""
    params = [ticker] if ticker else []
    with connect_db(cfg.paths.duckdb_path, read_only=True) as conn:
        return conn.execute(
            f"SELECT * FROM sentiment_queries {where} ORDER BY created_at DESC",
            params,
        ).df()


def load_recent_poll_runs(cfg: AppConfig, limit: int = 10) -> pd.DataFrame:
    ensure_ready(cfg)
    with connect_db(cfg.paths.duckdb_path, read_only=True) as conn:
        return conn.execute(
            "SELECT * FROM poll_runs ORDER BY started_at DESC LIMIT ?",
            [limit],
        ).df()


def load_ticker_meta(cfg: AppConfig) -> pd.DataFrame:
    if not cfg.paths.meta_parquet.is_file():
        return pd.DataFrame()
    return pd.read_parquet(cfg.paths.meta_parquet)


def load_ticker_table(cfg: AppConfig) -> pd.DataFrame:
    """Fast DuckDB summary table of all tickers with latest price, 1d %, RVOL, and company info."""
    if not cfg.paths.meta_parquet.is_file():
        return pd.DataFrame()
    if not cfg.paths.daily_parquet.is_file():
        return load_ticker_meta(cfg)

    sql = f"""
    WITH ranked AS (
        SELECT
            ticker,
            date::DATE AS date,
            close,
            volume,
            dollar_volume,
            ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) AS rn
        FROM read_parquet('{cfg.paths.daily_parquet}')
    ),
    latest AS (
        SELECT
            ticker,
            MAX(CASE WHEN rn = 1 THEN date END) AS latest_date,
            MAX(CASE WHEN rn = 1 THEN close END) AS latest_close,
            MAX(CASE WHEN rn = 2 THEN close END) AS prev_close,
            MAX(CASE WHEN rn = 1 THEN volume END) AS latest_volume,
            AVG(CASE WHEN rn BETWEEN 2 AND 21 THEN volume END) AS avg_vol_20d,
            MEDIAN(CASE WHEN rn <= 20 THEN dollar_volume END) AS median_dollar_vol_20d
        FROM ranked
        WHERE rn <= 21
        GROUP BY ticker
    )
    SELECT
        m.ticker,
        COALESCE(m.name, m.short_name, m.ticker) AS name,
        m.market,
        m.exchange,
        m.currency,
        m.market_cap_tier,
        m.market_cap,
        m.float_shares,
        m.short_percent_of_float,
        m.sector,
        m.industry,
        l.latest_date,
        l.latest_close,
        CASE
            WHEN l.prev_close > 0 THEN ROUND(((l.latest_close / l.prev_close) - 1.0) * 100.0, 2)
            ELSE NULL
        END AS change_1d_pct,
        CASE
            WHEN l.avg_vol_20d > 0 THEN ROUND(l.latest_volume / l.avg_vol_20d, 2)
            ELSE NULL
        END AS rvol,
        l.median_dollar_vol_20d
    FROM read_parquet('{cfg.paths.meta_parquet}') m
    LEFT JOIN latest l ON m.ticker = l.ticker
    ORDER BY m.ticker
    """
    with duckdb.connect(":memory:") as conn:
        return conn.execute(sql).df()


def load_ticker_daily_indicators(cfg: AppConfig, ticker: str) -> pd.DataFrame:
    if not cfg.paths.daily_parquet.is_file():
        return pd.DataFrame()
    with duckdb.connect(":memory:") as conn:
        df = conn.execute(
            f"SELECT * FROM read_parquet('{cfg.paths.daily_parquet}') WHERE ticker = ? ORDER BY date",
            [ticker],
        ).df()
    if df.empty:
        return df
    return compute_all_indicators(df, cfg.indicators)


def load_ticker_intraday_5m(cfg: AppConfig, ticker: str, max_months: int = 2) -> pd.DataFrame:
    """Load recent 5-minute parquet bars from raw collector storage (read-only)."""
    folder: Path = cfg.paths.raw_intraday_dir / "5m" / ticker
    if not folder.is_dir():
        return pd.DataFrame()
    files = sorted(folder.glob("*.parquet"))[-max_months:]
    if not files:
        return pd.DataFrame()
    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames).sort_index()
    df = df.reset_index().rename(
        columns={
            "Datetime": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    # Normalize London GBp intraday prices if applicable
    meta = load_ticker_meta(cfg)
    divisor = 1.0
    if not meta.empty and ticker in set(meta["ticker"]):
        divisor = float(meta.loc[meta["ticker"] == ticker, "price_divisor"].iloc[0] or 1.0)
    if divisor != 1.0:
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] / divisor
    return df
