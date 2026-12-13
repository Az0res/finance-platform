"""Configuration and path resolution for finance-platform."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (does not overwrite already-set environment variables)."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    lists_dir: Path
    analytics_dir: Path
    backup_dir: Path | None = None

    @property
    def raw_data_dir(self) -> Path:
        return self.raw_dir / "data"

    @property
    def raw_intraday_dir(self) -> Path:
        return self.raw_dir / "intraday"

    @property
    def raw_info_dir(self) -> Path:
        return self.raw_dir / "info"

    @property
    def curated_dir(self) -> Path:
        return self.analytics_dir / "curated"

    @property
    def daily_dir(self) -> Path:
        return self.curated_dir / "daily_bars"

    @property
    def daily_parquet_glob(self) -> str:
        return str(self.daily_dir / "*.parquet")

    def has_daily_data(self) -> bool:
        return self.daily_dir.is_dir() and any(self.daily_dir.glob("*.parquet"))

    @property
    def meta_parquet(self) -> Path:
        return self.curated_dir / "ticker_meta.parquet"

    @property
    def summary_parquet(self) -> Path:
        return self.curated_dir / "ticker_summary.parquet"

    @property
    def meme_rockets_parquet(self) -> Path:
        return self.curated_dir / "meme_rockets.parquet"

    @property
    def duckdb_path(self) -> Path:
        return self.analytics_dir / "platform.duckdb"


@dataclass(frozen=True)
class AppConfig:
    paths: Paths
    raw: dict[str, Any]

    @property
    def ingest(self) -> dict[str, Any]:
        return self.raw.get("ingest", {})

    @property
    def universe(self) -> dict[str, Any]:
        return self.raw.get("universe", {})

    @property
    def indicators(self) -> dict[str, Any]:
        return self.raw.get("indicators", {})

    @property
    def strategies(self) -> dict[str, Any]:
        return self.raw.get("strategies", {})

    @property
    def exits(self) -> dict[str, Any]:
        return self.raw.get("exits", {})

    def exit_config_for(self, strategy_id: str | None = None) -> dict[str, Any]:
        """Return effective exit config for a strategy (global `exits` merged with `strategy_exits`)."""
        base = dict(self.exits)
        if strategy_id:
            overrides = (self.raw.get("strategy_exits") or {}).get(strategy_id) or {}
            base.update(overrides)
        return base

    @property
    def schedule(self) -> dict[str, Any]:
        return self.raw.get("schedule", {})


def _resolve_path(value: str, base: Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def load_config(
    config_path: Path | None = None,
    raw_dir: Path | None = None,
    lists_dir: Path | None = None,
    analytics_dir: Path | None = None,
) -> AppConfig:
    """Load YAML config and resolve storage paths from args, env vars, or defaults."""
    _load_dotenv(PROJECT_ROOT / ".env")

    cfg_file = config_path or _resolve_path(
        os.environ.get("FINANCE_CONFIG", "config/default.yaml"), PROJECT_ROOT
    )
    raw_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}

    resolved_raw = raw_dir or _resolve_path(
        os.environ.get("FINANCE_RAW_DIR", "sample_data/raw"), PROJECT_ROOT
    )
    resolved_lists = lists_dir or _resolve_path(
        os.environ.get("FINANCE_LISTS_DIR", "sample_data/tickers"), PROJECT_ROOT
    )
    resolved_analytics = analytics_dir or _resolve_path(
        os.environ.get("FINANCE_ANALYTICS_DIR", "sample_data/analytics"), PROJECT_ROOT
    )
    raw_backup = os.environ.get("FINANCE_BACKUP_DIR", "").strip()
    resolved_backup = _resolve_path(raw_backup, PROJECT_ROOT) if raw_backup else None

    return AppConfig(
        paths=Paths(
            raw_dir=resolved_raw,
            lists_dir=resolved_lists,
            analytics_dir=resolved_analytics,
            backup_dir=resolved_backup,
        ),
        raw=raw_cfg,
    )
