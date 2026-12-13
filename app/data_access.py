"""Read-only DuckDB and Parquet data-access helpers for the Streamlit Web UI.

All multi-ticker reads are cached with `@st.cache_data` (no TTL expiry —
invalidated automatically whenever file mtime/size changes) so repeated clicks,
filtering, and navigation stay sub-second on a Raspberry Pi.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

try:
    import streamlit as st

    _cache_data = st.cache_data
except Exception:  # pragma: no cover - fallback when imported without Streamlit
    def _cache_data(**_kw):
        def _wrap(fn):
            return fn

        return _wrap

from platform_core.config import AppConfig
from platform_core.db import connect_db, init_db
from platform_core.indicators import compute_all_indicators


def _file_stamp(paths: list[Path]) -> tuple[tuple[str, float, int], ...]:
    items = []
    for p in paths:
        if p.is_file():
            st_res = p.stat()
            items.append((p.name, round(st_res.st_mtime, 2), st_res.st_size))
    return tuple(items)


def _db_stamp(cfg: AppConfig) -> tuple[tuple[str, float, int], ...]:
    wal = Path(f"{cfg.paths.duckdb_path}.wal")
    return _file_stamp([cfg.paths.duckdb_path, wal, cfg.paths.meta_parquet])


def _curated_stamp(cfg: AppConfig) -> tuple[tuple[str, float, int], ...]:
    shards = sorted(cfg.paths.daily_dir.glob("*.parquet")) if cfg.paths.daily_dir.is_dir() else []
    return _file_stamp([cfg.paths.meta_parquet, *shards])


def _safe_shard_name(market: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (market or "").strip())
    return cleaned or "other"


def ensure_ready(cfg: AppConfig) -> None:
    init_db(cfg.paths.duckdb_path)


@_cache_data(show_spinner=False)
def _cached_sidebar_counts(db_path_str: str, _stamp: tuple) -> tuple[int, int]:
    with connect_db(Path(db_path_str), read_only=True) as conn:
        open_sigs = int(
            conn.execute("SELECT COUNT(*) FROM triggered_signals WHERE status = 'open'").fetchone()[0]
        )
        active_setups = int(
            conn.execute("SELECT COUNT(*) FROM setup_candidates WHERE status = 'active'").fetchone()[0]
        )
    return open_sigs, active_setups


def load_sidebar_counts(cfg: AppConfig) -> tuple[int, int]:
    """Return (open_triggered_signals_count, active_latent_setups_count) with minimal DB work."""
    ensure_ready(cfg)
    return _cached_sidebar_counts(str(cfg.paths.duckdb_path), _db_stamp(cfg))


@_cache_data(show_spinner=False)
def _cached_ticker_meta(meta_path_str: str, _stamp: tuple) -> pd.DataFrame:
    return pd.read_parquet(meta_path_str)


def load_ticker_meta(cfg: AppConfig) -> pd.DataFrame:
    if not cfg.paths.meta_parquet.is_file():
        return pd.DataFrame()
    return _cached_ticker_meta(str(cfg.paths.meta_parquet), _file_stamp([cfg.paths.meta_parquet])).copy()


@_cache_data(show_spinner=False)
def _cached_triggered_signals(
    db_path_str: str,
    meta_path_str: str,
    status: str | None,
    _stamp: tuple,
) -> pd.DataFrame:
    where = "WHERE ts.status = ?" if status else ""
    params = [status] if status else []
    with connect_db(Path(db_path_str), read_only=True) as conn:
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
    meta_p = Path(meta_path_str)
    if df.empty or not meta_p.is_file():
        return df
    meta = pd.read_parquet(meta_p)[["ticker", "name", "market", "currency", "market_cap_tier", "short_percent_of_float"]]
    return df.merge(meta, on="ticker", how="left")


def load_triggered_signals(cfg: AppConfig, status: str | None = "open") -> pd.DataFrame:
    ensure_ready(cfg)
    return _cached_triggered_signals(
        str(cfg.paths.duckdb_path),
        str(cfg.paths.meta_parquet),
        status,
        _db_stamp(cfg),
    ).copy()


def load_signal_by_id(cfg: AppConfig, signal_id: str) -> dict[str, Any] | None:
    df = load_triggered_signals(cfg, status=None)
    if df.empty:
        return None
    sub = df[df["signal_id"] == signal_id]
    if sub.empty:
        return None
    return sub.iloc[0].to_dict()


@_cache_data(show_spinner=False)
def _cached_after_action_reports(db_path_str: str, _stamp: tuple) -> pd.DataFrame:
    with connect_db(Path(db_path_str), read_only=True) as conn:
        return conn.execute(
            "SELECT * FROM after_action_reports ORDER BY exit_at DESC"
        ).df()


def load_after_action_reports(cfg: AppConfig) -> pd.DataFrame:
    ensure_ready(cfg)
    return _cached_after_action_reports(str(cfg.paths.duckdb_path), _db_stamp(cfg)).copy()


@_cache_data(show_spinner=False)
def _cached_active_setups(db_path_str: str, meta_path_str: str, _stamp: tuple) -> pd.DataFrame:
    with connect_db(Path(db_path_str), read_only=True) as conn:
        df = conn.execute(
            "SELECT * FROM setup_candidates WHERE status = 'active' ORDER BY detected_at DESC"
        ).df()
    meta_p = Path(meta_path_str)
    if df.empty or not meta_p.is_file():
        return df
    meta = pd.read_parquet(meta_p)[["ticker", "name", "market", "market_cap_tier", "short_percent_of_float"]]
    return df.merge(meta, on="ticker", how="left")


def load_active_setups(cfg: AppConfig) -> pd.DataFrame:
    ensure_ready(cfg)
    return _cached_active_setups(
        str(cfg.paths.duckdb_path),
        str(cfg.paths.meta_parquet),
        _db_stamp(cfg),
    ).copy()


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


@_cache_data(show_spinner=False)
def _cached_summary_parquet(summary_path_str: str, _stamp: tuple) -> pd.DataFrame:
    return pd.read_parquet(summary_path_str)


@_cache_data(show_spinner=False)
def _cached_ticker_table_fallback(meta_path_str: str, daily_glob: str, _stamp: tuple) -> pd.DataFrame:
    sql = f"""
    WITH ranked AS (
        SELECT
            ticker,
            date::DATE AS date,
            close,
            volume,
            dollar_volume,
            ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) AS rn
        FROM read_parquet('{daily_glob}')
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
    FROM read_parquet('{meta_path_str}') m
    LEFT JOIN latest l ON m.ticker = l.ticker
    ORDER BY m.ticker
    """
    with duckdb.connect(":memory:") as conn:
        df = conn.execute(sql).df()
    if not df.empty:
        from urllib.parse import quote

        def _fmt_mc(v):
            if v is None or v != v:
                return "n/a"
            f = float(v)
            if f >= 1e9:
                return f"{f / 1e9:.2f}B"
            if f >= 1e6:
                return f"{f / 1e6:.0f}M"
            return f"{f:,.0f}"

        df["market_cap_fmt"] = df["market_cap"].map(_fmt_mc)
        df["short_pct_display"] = (df["short_percent_of_float"] * 100.0).round(1)
        df["yahoo_url"] = [f"https://finance.yahoo.com/quote/{quote(str(t), safe='')}" for t in df["ticker"]]
    return df


@_cache_data(show_spinner=False)
def _cached_meme_rockets(rockets_path_str: str, _stamp: tuple) -> pd.DataFrame:
    return pd.read_parquet(rockets_path_str)


def load_meme_rockets(cfg: AppConfig) -> pd.DataFrame:
    """Load pre-computed clean >= +100% historical Meme Rockets catalog (~5 ms cached)."""
    if not cfg.paths.meme_rockets_parquet.is_file():
        return pd.DataFrame()
    return _cached_meme_rockets(
        str(cfg.paths.meme_rockets_parquet),
        _file_stamp([cfg.paths.meme_rockets_parquet]),
    ).copy()


def load_ticker_table(cfg: AppConfig) -> pd.DataFrame:
    """Fast ticker summary table — reads pre-materialized ticker_summary.parquet (~15 ms)."""
    if cfg.paths.summary_parquet.is_file():
        return _cached_summary_parquet(
            str(cfg.paths.summary_parquet),
            _file_stamp([cfg.paths.summary_parquet]),
        ).copy()
    if not cfg.paths.meta_parquet.is_file():
        return pd.DataFrame()
    if not cfg.paths.has_daily_data():
        return load_ticker_meta(cfg)
    return _cached_ticker_table_fallback(
        str(cfg.paths.meta_parquet),
        cfg.paths.daily_parquet_glob,
        _curated_stamp(cfg),
    ).copy()


@_cache_data(show_spinner=False, max_entries=128)
def _cached_ticker_daily_indicators(
    parquet_source: str,
    ticker: str,
    ind_cfg_items: tuple,
    _stamp: tuple,
) -> pd.DataFrame:
    with duckdb.connect(":memory:") as conn:
        df = conn.execute(
            f"SELECT * FROM read_parquet('{parquet_source}') WHERE ticker = ? ORDER BY date",
            [ticker],
        ).df()
    if df.empty:
        return df
    # Reconstruct plain dict for compute_all_indicators
    cfg_dict = {k: dict(v) if isinstance(v, tuple) else v for k, v in ind_cfg_items}
    return compute_all_indicators(df, cfg_dict)


def _freeze_cfg(d: dict[str, Any]) -> tuple:
    items = []
    for k, v in sorted(d.items()):
        items.append((k, _freeze_cfg(v) if isinstance(v, dict) else v))
    return tuple(items)


def load_ticker_daily_indicators(cfg: AppConfig, ticker: str) -> pd.DataFrame:
    """Load daily bars + Derek Banas indicators for one ticker using market shard pruning + cache."""
    if not cfg.paths.has_daily_data():
        return pd.DataFrame()

    # Prune directly to the ticker's market shard when known
    parquet_source = cfg.paths.daily_parquet_glob
    stamp_paths: list[Path] = sorted(cfg.paths.daily_dir.glob("*.parquet"))
    meta = load_ticker_meta(cfg)
    if not meta.empty:
        match = meta.loc[meta["ticker"] == ticker, "market"]
        if not match.empty:
            raw_mkt = match.iloc[0]
            shard_name = _safe_shard_name("" if pd.isna(raw_mkt) else str(raw_mkt))
            shard_path = cfg.paths.daily_dir / f"{shard_name}.parquet"
            if shard_path.is_file():
                parquet_source = str(shard_path)
                stamp_paths = [shard_path]

    return _cached_ticker_daily_indicators(
        parquet_source,
        ticker,
        _freeze_cfg(cfg.indicators),
        _file_stamp(stamp_paths),
    ).copy()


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
    meta = load_ticker_meta(cfg)
    divisor = 1.0
    if not meta.empty and ticker in set(meta["ticker"]):
        divisor = float(meta.loc[meta["ticker"] == ticker, "price_divisor"].iloc[0] or 1.0)
    if divisor != 1.0:
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] / divisor
    return df
