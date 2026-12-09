"""Incremental ingestion from raw collector files into curated Parquet + DuckDB.

Reads raw collector outputs READ-ONLY:
  - <raw_dir>/data/<TICKER>.csv
  - <raw_dir>/info/latest.csv
  - <lists_dir>/*.csv

Writes normalized curated Parquet files into <analytics_dir>/curated/:
  - daily_bars.parquet  (London GBp normalized to GBP, plus dollar_volume)
  - ticker_meta.parquet (universe list + company info + market_cap_tier)

Incremental design: tracks each CSV's mtime in DuckDB `ingest_state`, so daily
runs on a 4 GB Raspberry Pi only parse newly updated ticker files.
"""
from __future__ import annotations

import argparse
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from platform_core.config import AppConfig, load_config
from platform_core.db import connect_db, init_db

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


@dataclass(frozen=True)
class IngestStats:
    scanned_files: int
    updated_tickers: int
    removed_tickers: int
    total_tickers: int
    total_rows: int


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

    # Normalize column names to snake_case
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

    if "currency" not in meta.columns:
        meta["currency"] = None
    if "market" not in meta.columns:
        meta["market"] = ""

    raw_currencies = [
        _infer_currency(t, c) for t, c in zip(meta["ticker"], meta["currency"])
    ]
    meta["raw_currency"] = raw_currencies
    meta["currency"] = ["GBP" if c == "GBp" else c for c in raw_currencies]
    meta["price_divisor"] = [100.0 if c == "GBp" else 1.0 for c in raw_currencies]

    cap_tiers = cfg.universe.get("cap_tiers", {})
    meta["market_cap_tier"] = [
        _classify_cap_tier(mc, cap_tiers) for mc in meta["market_cap"]
    ]
    return meta.sort_values("ticker").reset_index(drop=True)


def _read_single_daily_csv(
    csv_path: Path,
    ticker: str,
    market: str,
    currency: str,
    price_divisor: float,
) -> pd.DataFrame:
    df = pd.read_csv(
        csv_path,
        dtype={"Ticker": str},
        keep_default_na=False,
        na_values=[""],
    )
    if df.empty or "Date" not in df.columns:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["Date"], errors="coerce")
    out["ticker"] = ticker
    out["market"] = market
    out["currency"] = currency

    for src, dst in [
        ("Open", "open"),
        ("High", "high"),
        ("Low", "low"),
        ("Close", "close"),
        ("Adj Close", "adj_close"),
    ]:
        vals = pd.to_numeric(df.get(src), errors="coerce")
        out[dst] = vals / price_divisor if price_divisor != 1.0 else vals

    out["volume"] = pd.to_numeric(df.get("Volume"), errors="coerce").fillna(0.0)
    out["dollar_volume"] = out["close"] * out["volume"]
    out = out.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return out[DAILY_COLUMNS]


def run_incremental_ingest(
    cfg: AppConfig,
    full_rebuild: bool = False,
    tickers_filter: Iterable[str] | None = None,
) -> IngestStats:
    """Incrementally sync raw daily CSVs and metadata into curated Parquet + DuckDB."""
    raw_data_dir = cfg.paths.raw_data_dir
    if not raw_data_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {raw_data_dir}")

    cfg.paths.curated_dir.mkdir(parents=True, exist_ok=True)
    init_db(cfg.paths.duckdb_path)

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

    with connect_db(cfg.paths.duckdb_path) as conn:
        if full_rebuild or not cfg.paths.daily_parquet.is_file():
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

        if not changed_tickers and not removed_tickers and cfg.paths.daily_parquet.is_file():
            existing_rows = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM read_parquet('{cfg.paths.daily_parquet}')"
                ).fetchone()[0]
            )
            log.info("Incremental ingest: 0 changed files (%d tickers, %d rows up to date)", len(all_csvs), existing_rows)
            return IngestStats(
                scanned_files=len(all_csvs),
                updated_tickers=0,
                removed_tickers=0,
                total_tickers=len(all_csvs),
                total_rows=existing_rows,
            )

        new_frames: list[pd.DataFrame] = []
        state_updates: list[tuple] = []
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

        for ticker in changed_tickers:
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

            df = _read_single_daily_csv(all_csvs[ticker], ticker, market, currency, divisor)
            if not df.empty:
                new_frames.append(df)
                last_dt = df["date"].iloc[-1].date()
            else:
                last_dt = None
            state_updates.append((ticker, current_mtimes[ticker], last_dt, len(df), now_utc))

        updated_df = pd.concat(new_frames, ignore_index=True) if new_frames else pd.DataFrame(columns=DAILY_COLUMNS)

        if not full_rebuild and cfg.paths.daily_parquet.is_file():
            replace_set = set(changed_tickers) | set(removed_tickers)
            existing_df = pd.read_parquet(cfg.paths.daily_parquet)
            kept_df = existing_df[~existing_df["ticker"].isin(replace_set)]
            combined = pd.concat([kept_df, updated_df], ignore_index=True)
        else:
            combined = updated_df

        if not combined.empty:
            combined = combined.sort_values(["ticker", "date"]).reset_index(drop=True)
        _atomic_write_parquet(combined, cfg.paths.daily_parquet)

        if full_rebuild:
            conn.execute("DELETE FROM ingest_state")
        if removed_tickers:
            conn.executemany("DELETE FROM ingest_state WHERE ticker = ?", [(t,) for t in removed_tickers])
        if state_updates:
            conn.executemany(
                """
                INSERT OR REPLACE INTO ingest_state (ticker, last_mtime, last_date, row_count, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                state_updates,
            )

    total_tickers = int(combined["ticker"].nunique()) if not combined.empty else 0
    log.info(
        "Ingest complete: scanned=%d updated=%d removed=%d total_tickers=%d total_rows=%d",
        len(all_csvs),
        len(changed_tickers),
        len(removed_tickers),
        total_tickers,
        len(combined),
    )
    return IngestStats(
        scanned_files=len(all_csvs),
        updated_tickers=len(changed_tickers),
        removed_tickers=len(removed_tickers),
        total_tickers=total_tickers,
        total_rows=len(combined),
    )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Incremental raw-to-curated Parquet/DuckDB ingest.")
    p.add_argument("--full", action="store_true", help="Rebuild curated Parquet from scratch.")
    p.add_argument("--tickers", nargs="+", help="Only ingest these tickers.")
    args = p.parse_args(argv)
    cfg = load_config()
    stats = run_incremental_ingest(cfg, full_rebuild=args.full, tickers_filter=args.tickers)
    print(stats)


if __name__ == "__main__":
    main()
