"""APScheduler worker for Raspberry Pi Docker deployment.

Runs:
  1. Daily batch (07:30 CET Tue-Sat): incremental ingest -> two-stage daily scan -> exits
  2. Intraday poll (every 15 min, 08:00-22:15 CET Mon-Fri): live trigger check on active setups
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from platform_core.config import AppConfig, load_config
from platform_core.db import connect_db
from platform_core.engine import run_daily_scan
from platform_core.ingest import run_incremental_ingest
from platform_core.live_poll import run_intraday_poll

log = logging.getLogger("platform.worker")


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def mirror_analytics_to_backup(cfg: AppConfig) -> None:
    """Mirror local Pi analytics store (DuckDB + curated Parquet) to NAS backup folder if configured."""
    backup_dir = cfg.paths.backup_dir
    if backup_dir is None or backup_dir.resolve() == cfg.paths.analytics_dir.resolve():
        return
    if not backup_dir.parent.is_dir():
        log.warning("Backup parent folder missing (%s); skipping NAS mirror", backup_dir.parent)
        return

    # Checkpoint WAL so platform.duckdb is self-contained before copying
    if cfg.paths.duckdb_path.is_file():
        with connect_db(cfg.paths.duckdb_path) as conn:
            conn.execute("CHECKPOINT")
        _atomic_copy_file(cfg.paths.duckdb_path, backup_dir / "platform.duckdb")

    curated_dst = backup_dir / "curated"
    for p in [cfg.paths.meta_parquet, cfg.paths.summary_parquet, cfg.paths.meme_rockets_parquet]:
        if p.is_file():
            _atomic_copy_file(p, curated_dst / p.name)
    if cfg.paths.daily_dir.is_dir():
        for shard in sorted(cfg.paths.daily_dir.glob("*.parquet")):
            _atomic_copy_file(shard, curated_dst / "daily_bars" / shard.name)

    log.info("Mirrored local analytics store to %s", backup_dir)


def job_daily_batch() -> None:
    cfg = load_config()
    log.info("Starting scheduled daily batch...")
    ingest_stats = run_incremental_ingest(cfg)
    scan_stats = run_daily_scan(cfg)
    mirror_analytics_to_backup(cfg)
    log.info("Scheduled daily batch finished: ingest=%s scan=%s", ingest_stats, scan_stats)


def job_intraday_poll() -> None:
    cfg = load_config()
    log.info("Starting scheduled 15-min intraday poll...")
    stats = run_intraday_poll(cfg)
    log.info("Scheduled intraday poll finished: %s", stats)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="finance-platform background scheduler worker.")
    p.add_argument("--once-daily", action="store_true", help="Run daily batch once and exit.")
    p.add_argument("--once-poll", action="store_true", help="Run intraday poll once and exit.")
    args = p.parse_args()

    if args.once_daily:
        job_daily_batch()
        return
    if args.once_poll:
        job_intraday_poll()
        return

    cfg = load_config()
    tz_name = str(cfg.schedule.get("timezone", "Europe/Berlin"))
    tz = ZoneInfo(tz_name)
    poll_mins = int(cfg.schedule.get("intraday_poll_minutes", 15))
    start_h = int(str(cfg.schedule.get("market_hours_start", "08:00")).split(":")[0])
    end_h = int(str(cfg.schedule.get("market_hours_end", "22:15")).split(":")[0])

    scheduler = BlockingScheduler(timezone=tz)
    scheduler.add_job(
        job_daily_batch,
        CronTrigger(day_of_week="tue-sat", hour=7, minute=30, timezone=tz),
        id="daily_batch",
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        job_intraday_poll,
        CronTrigger(
            day_of_week="mon-fri",
            hour=f"{start_h}-{end_h}",
            minute=f"*/{poll_mins}",
            timezone=tz,
        ),
        id="intraday_poll",
        max_instances=1,
        coalesce=True,
    )
    log.info(
        "Worker scheduler started (tz=%s, daily=07:30 Tue-Sat, poll=every %dm %02d:00-%02d:59 Mon-Fri)",
        tz_name,
        poll_mins,
        start_h,
        end_h,
    )
    scheduler.start()


if __name__ == "__main__":
    main()
