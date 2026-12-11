# finance-platform

Local, single-user Python analytics engine and Web UI for detecting **meme/momentum stock opportunities** on top of the existing Raspberry Pi + Synology NAS `finance` collector.

## Architecture Overview

- **Collector (untouched):** runs on the Raspberry Pi and writes raw daily CSVs, 5m intraday Parquet files, and weekly company info to `/mnt/NAS/finance`.
- **Low-RAM Curated Store (`platform_core/ingest.py`):** reads raw CSVs read-only and incrementally streams a rolling 3-year window into **market-partitioned Parquet shards** (`curated/daily_bars/<market>.parquet`, normalizing London `GBp -> GBP`) and DuckDB state into `/mnt/NAS/finance/analytics` — keeping peak RAM low (~100–300 MB) on a 4 GB Raspberry Pi.
- **Technical Toolkit (`platform_core/indicators.py` & `app/charts.py`):** anchored in Derek Banas's `Python4Finance` — Bollinger Bands, lookahead-free Ichimoku Cloud, Moving Averages, RVOL, ATR, daily/cumulative returns, rolling Sharpe, and interactive scroll-zoom Plotly charts.
- **Two-Stage Signal Engine (`platform_core/engine.py`, `platform_core/strategies/`):**
  - Stage 1: micro-, small-, and mid-cap US + EU universe filter (`platform_core/universe.py`)
  - Stage 2: internal **Latent Setups** (`setup_candidates`, hidden behind an opt-in Debug toggle)
  - Stage 3: actionable **Triggered Signals** (`squeeze_accumulation_breakout`, `post_surge_pullback`) ranked `strong` / `medium` / `low`
  - Stage 4–5: automatic hypothetical exit simulator (`platform_core/exits.py`) → **After-Action Reports** (`platform_core/backfill.py`)
- **Live 15-Min Poller & Worker (`platform_core/live_poll.py`, `worker/scheduler.py`):** polls Yahoo 5m bars every 15 min during EU/US market hours **only** for active Stage 2 setups.
- **Ad-hoc AI Ticker Research (`research/`):** gathers Reddit mentions, Yahoo Finance news, Google Trends/web buzz, and optional US options snapshot; synthesizes structured sentiment via a pluggable LLM (`gemini` default, `openai`, `anthropic`, `ollama`, or zero-cost local `heuristic` fallback) and saves every run to history.
- **Desktop Jupyter Drill-Down (`platform_core/notebook_gen.py`):** one-click downloadable pre-filled `.ipynb` notebooks from any ticker or signal (keeps Jupyter off the 4 GB Pi).

## Local Prototype Quick Start (Small Sample Subset)

```bash
# 1. Generate synthetic sample data matching the Pi collector layout
.venv/bin/python scripts/make_sample_data.py

# 2. Run incremental ingest + historical backfill + daily scan
.venv/bin/python -m platform_core.ingest
.venv/bin/python -m platform_core.backfill --lookback-days 200
.venv/bin/python -m platform_core.engine

# 3. Launch the local Streamlit Web UI (http://localhost:8501)
.venv/bin/streamlit run app/main.py
```

Run tests:
```bash
.venv/bin/pytest -v
```

## Raspberry Pi Deployment (Native `.venv` + `systemd`)

Runs natively under user `azo` (the same user that runs the collector, so NAS `0600` CSV permissions work cleanly without Docker overhead):

```bash
git clone git@github.com:Az0res/finance-platform.git ~/finance-platform
cd ~/finance-platform
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[ui,research]"

mkdir -p /mnt/NAS/finance/analytics
cp .env.example .env
# Edit .env:
#   FINANCE_RAW_DIR=/mnt/NAS/finance
#   FINANCE_LISTS_DIR=/home/azo/finance/tickers
#   FINANCE_ANALYTICS_DIR=/mnt/NAS/finance/analytics
#   (optional) GEMINI_API_KEY=...

# Initial curated ingest + historical KPI prefill
.venv/bin/python -m platform_core.ingest --full
.venv/bin/python -m platform_core.backfill --lookback-days 400
.venv/bin/python -m platform_core.engine

# Install & enable systemd services (Web UI on :8501 + background scheduler)
sudo cp deploy/finance-platform-webui.service /etc/systemd/system/
sudo cp deploy/finance-platform-worker.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now finance-platform-webui finance-platform-worker
```

Then open `http://<pi-hostname>:8501` on your local network.
