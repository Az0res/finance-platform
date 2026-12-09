# finance-platform

Local, single-user Python analytics engine and Dockerized Web UI for detecting **meme/momentum stock opportunities** on top of the existing Raspberry Pi + Synology NAS `finance` collector.

## Architecture Overview

- **Collector (untouched):** runs on the Raspberry Pi and writes raw daily CSVs, 5m intraday Parquet files, and weekly company info to `/mnt/NAS/finance`.
- **Curated Store (`platform_core/ingest.py`):** reads raw data read-only and incrementally writes normalized Parquet files (including London `GBp -> GBP` conversion) and DuckDB tables into `/mnt/NAS/finance/analytics`.
- **Technical Toolkit (`platform_core/indicators.py`):** anchored in Derek Banas's `Python4Finance` — Bollinger Bands, Ichimoku Cloud, Moving Averages, RVOL, ATR, daily/cumulative returns, and rolling Sharpe.
- **Two-Stage Signal Engine (Phase 2):** internal **Latent Setups** → actionable **Triggered Signals** (breakout / pullback) → automatic hypothetical exit modelling & After-Action Reports.
- **Web UI & Worker (Phases 3–5):** Dockerized Streamlit UI + 15-min background trigger poller on the Raspberry Pi, with downloadable pre-filled `.ipynb` notebooks for Desktop JupyterLab and an ad-hoc pluggable AI research/sentiment button.

## Local Development (Small Sample Subset)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Generate a small local sample dataset matching the real collector layout
.venv/bin/python scripts/make_sample_data.py

# Run incremental ingest + universe summary
.venv/bin/python -m platform_core.ingest

# Run tests
.venv/bin/pytest
```
