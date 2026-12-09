"""DuckDB schema initialization and connection helpers."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import duckdb

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ingest_state (
    ticker VARCHAR PRIMARY KEY,
    last_mtime DOUBLE NOT NULL,
    last_date DATE,
    row_count INTEGER NOT NULL,
    updated_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS setup_candidates (
    setup_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    strategy_id VARCHAR NOT NULL,
    strategy_version VARCHAR NOT NULL,
    detected_at TIMESTAMP NOT NULL,
    expires_at TIMESTAMP NOT NULL,
    status VARCHAR NOT NULL,          -- active | triggered | expired | invalidated
    setup_metrics_json VARCHAR,
    setup_rationale VARCHAR
);

CREATE TABLE IF NOT EXISTS triggered_signals (
    signal_id VARCHAR PRIMARY KEY,
    setup_id VARCHAR,
    ticker VARCHAR NOT NULL,
    strategy_id VARCHAR NOT NULL,
    strategy_version VARCHAR NOT NULL,
    triggered_at TIMESTAMP NOT NULL,
    trigger_type VARCHAR NOT NULL,    -- breakout | pullback
    trigger_source VARCHAR NOT NULL,  -- daily | intraday_poll | historical_prefill
    rank VARCHAR NOT NULL,            -- strong | medium | low
    score DOUBLE NOT NULL,
    entry_price DOUBLE NOT NULL,
    setup_rationale VARCHAR,
    trigger_rationale VARCHAR,
    rank_rationale VARCHAR,
    exit_plan_json VARCHAR,
    status VARCHAR NOT NULL           -- open | closed
);

CREATE TABLE IF NOT EXISTS after_action_reports (
    signal_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    strategy_id VARCHAR NOT NULL,
    strategy_version VARCHAR NOT NULL,
    rank VARCHAR NOT NULL,
    setup_at TIMESTAMP,
    triggered_at TIMESTAMP NOT NULL,
    trigger_type VARCHAR NOT NULL,
    entry_price DOUBLE NOT NULL,
    exit_at TIMESTAMP NOT NULL,
    exit_price DOUBLE NOT NULL,
    exit_reason VARCHAR NOT NULL,
    return_pct DOUBLE NOT NULL,
    holding_hours DOUBLE NOT NULL,
    mfe_pct DOUBLE,
    mae_pct DOUBLE,
    is_historical_prefill BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS sentiment_queries (
    query_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    signal_id VARCHAR,
    created_at TIMESTAMP NOT NULL,
    provider VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    sources_json VARCHAR,
    sentiment_label VARCHAR,
    hype_score DOUBLE,
    summary_md VARCHAR,
    catalysts_json VARCHAR,
    risks_json VARCHAR,
    raw_context_json VARCHAR
);

CREATE TABLE IF NOT EXISTS poll_runs (
    run_id VARCHAR PRIMARY KEY,
    kind VARCHAR NOT NULL,            -- daily_batch | intraday_poll
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    tickers_checked INTEGER DEFAULT 0,
    new_setups INTEGER DEFAULT 0,
    new_triggers INTEGER DEFAULT 0,
    exits_closed INTEGER DEFAULT 0,
    status VARCHAR NOT NULL,          -- running | ok | error
    error_msg VARCHAR
);
"""


def init_db(db_path: Path) -> None:
    """Create the DuckDB file and ensure all platform tables exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(SCHEMA_SQL)


@contextmanager
def connect_db(db_path: Path, read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    """Context manager around a DuckDB connection."""
    if not read_only:
        init_db(db_path)
    conn = duckdb.connect(str(db_path), read_only=read_only)
    try:
        yield conn
    finally:
        conn.close()
