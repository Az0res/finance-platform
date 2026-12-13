"""Low-RAM incremental ingestion from raw collector files into market-partitioned Parquet + DuckDB.

Reads raw collector outputs READ-ONLY:
  - <raw_dir>/data/<TICKER>.csv
  - <raw_dir>/info/latest.csv
  - <lists_dir>/*.csv

Writes normalized curated Parquet files into <analytics_dir>/curated/:
  - daily_bars/<market>.parquet  (London GBp normalized to GBP, rolling lookback window)
  - ticker_meta.parquet          (universe list + company info + market_cap_tier)

Designed for a 4 GB Raspberry Pi handling 9,110+ tickers:
  - Tracks per-ticker CSV mtime in DuckDB `ingest_state` so daily runs only parse changed files.
  - Streams existing unchanged rows + updated CSV batches through `pyarrow.parquet.ParquetWriter`
    per market shard, keeping peak RAM bounded (~100-200 MB even on a full rebuild).
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from platform_core.config import AppConfig, load_config
from platform_core.db import connect_db, init_db
from platform_core.meme_rockets import build_meme_rockets_catalog

log = logging.getLogger("platform.ingest")

# Preserve ticker "NA" (Nano Labs) as a literal string rather than NaN.
_STR_CSV_KW = {"dtype": str, "keep_default_na": False, "na_values": [""]}

SUFFIX_CURRENCY_FALLBACK = {
    "": "USD",
    "L": "GBp",
    "DE": "EUR",
    "PA": "EUR",
    "AS": "EUR",
    "BR": "EUR",
    "LS": "EUR",
    "MI": "EUR",
    "IR": "EUR",
    "OL": "NOK",
}

DAILY_COLUMNS = [
    "date",
    "ticker",
    "market",
    "currency",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dollar_volume",
]

DAILY_SCHEMA = pa.schema(
    [
        ("date", pa.timestamp("ns")),
        ("ticker", pa.string()),
        ("market", pa.string()),
        ("currency", pa.string()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("adj_close", pa.float64()),
        ("volume", pa.float64()),
        ("dollar_volume", pa.float64()),
    ]
)


@dataclass(frozen=True)
class IngestStats:
    scanned_files: int
    updated_tickers: int
    removed_tickers: int
    shards_written: int
    total_tickers: int
    total_rows: int


def _safe_shard_name(market: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (market or "").strip())
    return cleaned or "other"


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


def _infer_currency(ticker: str, info_currency: str | None) -> str:
    if info_currency and isinstance(info_currency, str) and info_currency.strip():
        return info_currency.strip()
    suffix = ticker.rsplit(".", 1)[1] if "." in ticker else ""
    return SUFFIX_CURRENCY_FALLBACK.get(suffix, "USD")


def _classify_cap_tier(market_cap: float | None, cap_tiers: dict) -> str:
    if market_cap is None or pd.isna(market_cap) or market_cap <= 0:
        return "unknown"
    micro_max = float(cap_tiers.get("micro_max", 300_000_000))
    small_max = float(cap_tiers.get("small_max", 2_000_000_000))
    mid_max = float(cap_tiers.get("mid_max", 10_000_000_000))
    if market_cap < micro_max:
        return "micro"
    if market_cap < small_max:
        return "small"
    if market_cap <= mid_max:
        return "mid"
    return "large"


def build_ticker_meta(cfg: AppConfig) -> pd.DataFrame:
    """Join tickers/*.csv and info/latest.csv into a single metadata table."""
    frames: list[pd.DataFrame] = []
    if cfg.paths.lists_dir.is_dir():
        for csv_path in sorted(cfg.paths.lists_dir.glob("*.csv")):
            if csv_path.name.startswith("_"):
                continue
            df = pd.read_csv(csv_path, **_STR_CSV_KW)
            if "Ticker" not in df.columns:
                continue
            df = df.rename(
                columns={"Ticker": "ticker", "Name": "name", "ISIN": "isin", "Exchange": "exchange"}
            )
            df["market"] = csv_path.stem
            frames.append(df[["ticker", "name", "isin", "exchange", "market"]])

    if frames:
        meta = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["ticker"], keep="first")
    else:
        meta = pd.DataFrame(columns=["ticker", "name", "isin", "exchange", "market"])

    info_path = cfg.paths.raw_info_dir / "latest.csv"
    if info_path.is_file():
        info = pd.read_csv(
            info_path,
            dtype={"Ticker": str},
            keep_default_na=False,
            na_values=[""],
        ).rename(columns={"Ticker": "ticker"})
        keep_cols = [
            c
            for c in [
                "ticker",
                "InfoDate",
                "quoteType",
                "shortName",
                "currency",
                "financialCurrency",
                "country",
                "sector",
                "industry",
                "marketCap",
                "enterpriseValue",
                "sharesOutstanding",
                "floatShares",
                "beta",
                "heldPercentInsiders",
                "heldPercentInstitutions",
                "shortPercentOfFloat",
            ]
            if c in info.columns
        ]
        info = info[keep_cols].drop_duplicates(subset=["ticker"], keep="last")
        meta = meta.merge(info, on="ticker", how="outer")

    rename_map = {
        "InfoDate": "info_date",
        "quoteType": "quote_type",
        "shortName": "short_name",
        "financialCurrency": "financial_currency",
        "marketCap": "market_cap",
        "enterpriseValue": "enterprise_value",
        "sharesOutstanding": "shares_outstanding",
        "floatShares": "float_shares",
        "heldPercentInsiders": "held_percent_insiders",
        "heldPercentInstitutions": "held_percent_institutions",
        "shortPercentOfFloat": "short_percent_of_float",
    }
    meta = meta.rename(columns={k: v for k, v in rename_map.items() if k in meta.columns})

    for col in [
        "market_cap",
        "enterprise_value",
        "shares_outstanding",
        "float_shares",
        "beta",
        "held_percent_insiders",
        "held_percent_institutions",
        "short_percent_of_float",
    ]:
        if col in meta.columns:
            meta[col] = pd.to_numeric(meta[col], errors="coerce")
        else:
            meta[col] = np.nan

    for col in [
        "info_date",
        "quote_type",
        "short_name",
        "financial_currency",
        "country",
        "sector",
        "industry",
    ]:
        if col not in meta.columns:
            meta[col] = None

    if "currency" not in meta.columns:
        meta["currency"] = None
    if "market" not in meta.columns:
        meta["market"] = ""

    raw_currencies = [_infer_currency(t, c) for t, c in zip(meta["ticker"], meta["currency"])]
    meta["raw_currency"] = raw_currencies
    meta["currency"] = ["GBP" if c == "GBp" else c for c in raw_currencies]
    meta["price_divisor"] = [100.0 if c == "GBp" else 1.0 for c in raw_currencies]

    cap_tiers = cfg.universe.get("cap_tiers", {})
    meta["market_cap_tier"] = [_classify_cap_tier(mc, cap_tiers) for mc in meta["market_cap"]]
    return meta.sort_values("ticker").reset_index(drop=True)


def _read_single_daily_csv(
    csv_path: Path,
    ticker: str,
    market: str,
    currency: str,
    price_divisor: float,
    cutoff_ts: pd.Timestamp | None,
) -> pd.DataFrame:
    df = pd.read_csv(
        csv_path,
        dtype={"Ticker": str},
        keep_default_na=False,
        na_values=[""],
    )
    if df.empty or "Date" not in df.columns:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    dates = pd.to_datetime(df["Date"], errors="coerce")
    if cutoff_ts is not None:
        mask = dates >= cutoff_ts
        df = df.loc[mask]
        dates = dates.loc[mask]
        if df.empty:
            return pd.DataFrame(columns=DAILY_COLUMNS)

    out = pd.DataFrame()
    out["date"] = dates.astype("datetime64[ns]")
    out["ticker"] = str(ticker)
    out["market"] = str(market)
    out["currency"] = str(currency)

    for src, dst in [
        ("Open", "open"),
        ("High", "high"),
        ("Low", "low"),
        ("Close", "close"),
        ("Adj Close", "adj_close"),
    ]:
        vals = pd.to_numeric(df.get(src), errors="coerce").astype("float64")
        out[dst] = vals / price_divisor if price_divisor != 1.0 else vals

    out["volume"] = pd.to_numeric(df.get("Volume"), errors="coerce").fillna(0.0).astype("float64")
    out["dollar_volume"] = (out["close"] * out["volume"]).astype("float64")
    out = out.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return out[DAILY_COLUMNS]


def _rewrite_market_shard(
    shard_path: Path,
    changed_tickers: list[str],
    removed_tickers: set[str],
    all_csvs: dict[str, Path],
    meta_lookup: dict[str, dict],
    current_mtimes: dict[str, float],
    cutoff_ts: pd.Timestamp | None,
    batch_size: int,
    full_rebuild: bool,
    now_utc: datetime,
) -> tuple[list[tuple], int]:
    """Stream unchanged rows + updated CSV batches into a market shard atomically."""
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=shard_path.parent, prefix=f".{shard_path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)

    replace_set = set(changed_tickers) | removed_tickers
    state_updates: list[tuple] = []
    rows_written = 0

    try:
        with pq.ParquetWriter(tmp_path, DAILY_SCHEMA, compression="snappy") as writer:
            # 1. Stream unchanged rows from existing shard in bounded batches (low RAM)
            if not full_rebuild and shard_path.is_file():
                pf = pq.ParquetFile(shard_path)
                exclude_arr = pa.array(sorted(replace_set), type=pa.string()) if replace_set else None
                for batch in pf.iter_batches(batch_size=65_536):
                    tbl = pa.Table.from_batches([batch], schema=DAILY_SCHEMA)
                    if exclude_arr is not None:
                        keep_mask = pc.invert(pc.is_in(tbl["ticker"], value_set=exclude_arr))
                        tbl = tbl.filter(keep_mask)
                    if cutoff_ts is not None and tbl.num_rows > 0:
                        cutoff_scalar = pa.scalar(cutoff_ts.to_pydatetime(), type=pa.timestamp("ns"))
                        date_mask = pc.greater_equal(tbl["date"], cutoff_scalar)
                        tbl = tbl.filter(date_mask)
                    if tbl.num_rows > 0:
                        writer.write_table(tbl)
                        rows_written += tbl.num_rows

            # 2. Stream changed/new CSVs in small chunks
            for start in range(0, len(changed_tickers), batch_size):
                chunk = changed_tickers[start : start + batch_size]
                frames: list[pd.DataFrame] = []
                for ticker in chunk:
                    info = meta_lookup.get(ticker)
                    if info is not None:
                        market = str(info["market"] or "")
                        currency = str(info["currency"] or "USD")
                        divisor = float(info["price_divisor"] or 1.0)
                    else:
                        raw_ccy = _infer_currency(ticker, None)
                        market = ""
                        currency = "GBP" if raw_ccy == "GBp" else raw_ccy
                        divisor = 100.0 if raw_ccy == "GBp" else 1.0

                    df = _read_single_daily_csv(
                        all_csvs[ticker], ticker, market, currency, divisor, cutoff_ts=cutoff_ts
                    )
                    if not df.empty:
                        frames.append(df)
                        last_dt = df["date"].iloc[-1].date()
                    else:
                        last_dt = None
                    state_updates.append((ticker, current_mtimes[ticker], last_dt, len(df), now_utc))

                if frames:
                    chunk_df = pd.concat(frames, ignore_index=True)
                    tbl = pa.Table.from_pandas(chunk_df, schema=DAILY_SCHEMA, preserve_index=False)
                    writer.write_table(tbl)
                    rows_written += tbl.num_rows

        if rows_written > 0:
            os.chmod(tmp_path, 0o644)
            os.replace(tmp_path, shard_path)
        else:
            tmp_path.unlink(missing_ok=True)
            shard_path.unlink(missing_ok=True)
        return state_updates, rows_written
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def build_ticker_summary(cfg: AppConfig) -> int:
    """Pre-aggregate latest price, 1d %, RVOL, and company info into curated/ticker_summary.parquet.

    Allows Ticker Explorer to load ~9,100 rows in ~15 ms instead of scanning 6M+ daily rows.
    """
    if not cfg.paths.meta_parquet.is_file() or not cfg.paths.has_daily_data():
        return 0

    sql = f"""
    WITH ranked AS (
        SELECT
            ticker,
            date::DATE AS date,
            close,
            volume,
            dollar_volume,
            ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) AS rn
        FROM read_parquet('{cfg.paths.daily_parquet_glob}')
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
    with duckdb.connect(":memory:") as mem:
        df = mem.execute(sql).df()

    if not df.empty:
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

    _atomic_write_parquet(df, cfg.paths.summary_parquet)
    log.info("Wrote ticker_summary.parquet (%d rows)", len(df))
    return len(df)


def run_incremental_ingest(
    cfg: AppConfig,
    full_rebuild: bool = False,
    tickers_filter: Iterable[str] | None = None,
    lookback_years: int | None = None,
) -> IngestStats:
    """Incrementally sync raw daily CSVs into market-partitioned curated Parquet + DuckDB."""
    raw_data_dir = cfg.paths.raw_data_dir
    if not raw_data_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {raw_data_dir}")

    cfg.paths.daily_dir.mkdir(parents=True, exist_ok=True)
    init_db(cfg.paths.duckdb_path)

    # Clean up legacy monolithic daily_bars.parquet if migrating from an older build
    legacy_mono = cfg.paths.curated_dir / "daily_bars.parquet"
    if legacy_mono.is_file():
        legacy_mono.unlink()
        full_rebuild = True

    meta_df = build_ticker_meta(cfg)
    _atomic_write_parquet(meta_df, cfg.paths.meta_parquet)

    meta_lookup = meta_df.set_index("ticker")[["market", "currency", "price_divisor"]].to_dict("index")

    all_csvs = {
        p.stem: p
        for p in sorted(raw_data_dir.glob("*.csv"))
        if not p.name.startswith("_")
    }
    if tickers_filter is not None:
        wanted = set(tickers_filter)
        all_csvs = {t: p for t, p in all_csvs.items() if t in wanted}

    lb_years = int(cfg.ingest.get("lookback_years", 3)) if lookback_years is None else int(lookback_years)
    cutoff_ts: pd.Timestamp | None = (
        pd.Timestamp(date.today() - timedelta(days=int(lb_years * 365.25))) if lb_years > 0 else None
    )
    batch_size = max(50, int(cfg.ingest.get("csv_batch_size", 300)))

    has_existing = cfg.paths.has_daily_data()
    if full_rebuild:
        for old_shard in cfg.paths.daily_dir.glob("*.parquet"):
            old_shard.unlink()
        has_existing = False

    with connect_db(cfg.paths.duckdb_path) as conn:
        if full_rebuild or not has_existing:
            stored_state: dict[str, float] = {}
        else:
            rows = conn.execute("SELECT ticker, last_mtime FROM ingest_state").fetchall()
            stored_state = {r[0]: float(r[1]) for r in rows}

        changed_tickers: list[str] = []
        current_mtimes: dict[str, float] = {}
        for ticker, path in all_csvs.items():
            mtime = path.stat().st_mtime
            current_mtimes[ticker] = mtime
            if ticker not in stored_state or abs(stored_state[ticker] - mtime) > 1e-6:
                changed_tickers.append(ticker)

        removed_tickers = sorted(set(stored_state) - set(all_csvs)) if tickers_filter is None else []

        if not changed_tickers and not removed_tickers and cfg.paths.has_daily_data():
            if not cfg.paths.summary_parquet.is_file():
                build_ticker_summary(cfg)
            if not cfg.paths.meme_rockets_parquet.is_file():
                build_meme_rockets_catalog(cfg)
            row_count, tk_count = conn.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT ticker) FROM read_parquet('{cfg.paths.daily_parquet_glob}')"
            ).fetchone()
            log.info(
                "Incremental ingest: 0 changed files (%d tickers, %d rows up to date)",
                int(tk_count),
                int(row_count),
            )
            return IngestStats(
                scanned_files=len(all_csvs),
                updated_tickers=0,
                removed_tickers=0,
                shards_written=0,
                total_tickers=int(tk_count),
                total_rows=int(row_count),
            )

        # Group changed tickers by market shard
        changed_by_shard: dict[str, list[str]] = defaultdict(list)
        for ticker in changed_tickers:
            raw_mkt = (meta_lookup.get(ticker) or {}).get("market")
            mkt = "" if (raw_mkt is None or pd.isna(raw_mkt)) else str(raw_mkt)
            changed_by_shard[_safe_shard_name(mkt)].append(ticker)

        affected_shards = set(changed_by_shard.keys())
        removed_set = set(removed_tickers)
        if removed_set:
            # Removed tickers could reside in any existing shard
            for p in cfg.paths.daily_dir.glob("*.parquet"):
                affected_shards.add(p.stem)

        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        all_state_updates: list[tuple] = []
        shards_written = 0

        for shard_name in sorted(affected_shards):
            shard_path = cfg.paths.daily_dir / f"{shard_name}.parquet"
            updates, _ = _rewrite_market_shard(
                shard_path=shard_path,
                changed_tickers=changed_by_shard.get(shard_name, []),
                removed_tickers=removed_set,
                all_csvs=all_csvs,
                meta_lookup=meta_lookup,
                current_mtimes=current_mtimes,
                cutoff_ts=cutoff_ts,
                batch_size=batch_size,
                full_rebuild=full_rebuild,
                now_utc=now_utc,
            )
            all_state_updates.extend(updates)
            shards_written += 1

        if full_rebuild:
            conn.execute("DELETE FROM ingest_state")
        if removed_tickers:
            conn.executemany("DELETE FROM ingest_state WHERE ticker = ?", [(t,) for t in removed_tickers])
        if all_state_updates:
            conn.executemany(
                """
                INSERT OR REPLACE INTO ingest_state (ticker, last_mtime, last_date, row_count, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                all_state_updates,
            )

        if cfg.paths.has_daily_data():
            build_ticker_summary(cfg)
            build_meme_rockets_catalog(cfg)
            total_rows, total_tickers = conn.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT ticker) FROM read_parquet('{cfg.paths.daily_parquet_glob}')"
            ).fetchone()
        else:
            total_rows, total_tickers = 0, 0

    stats = IngestStats(
        scanned_files=len(all_csvs),
        updated_tickers=len(changed_tickers),
        removed_tickers=len(removed_tickers),
        shards_written=shards_written,
        total_tickers=int(total_tickers),
        total_rows=int(total_rows),
    )
    log.info("Ingest complete: %s", stats)
    return stats


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Low-RAM market-partitioned Parquet/DuckDB ingest.")
    p.add_argument("--full", action="store_true", help="Rebuild all curated market shards from scratch.")
    p.add_argument("--tickers", nargs="+", help="Only ingest these tickers.")
    p.add_argument(
        "--lookback-years",
        type=int,
        default=None,
        help="Rolling years to keep in curated Parquet (0 = full history; default from config).",
    )
    args = p.parse_args(argv)
    cfg = load_config()
    stats = run_incremental_ingest(
        cfg,
        full_rebuild=args.full,
        tickers_filter=args.tickers,
        lookback_years=args.lookback_years,
    )
    print(stats)


if __name__ == "__main__":
    main()
