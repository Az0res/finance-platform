"""Shared abstractions and deterministic ranking for two-stage signal strategies."""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class SetupCandidate:
    """Stage 2 latent setup (internal only — not surfaced as an actionable suggestion)."""

    setup_id: str
    ticker: str
    strategy_id: str
    strategy_version: str
    detected_at: datetime
    expires_at: datetime
    metrics: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""


@dataclass(frozen=True)
class TriggerResult:
    """Stage 3 actionable entry trigger fired from an active SetupCandidate."""

    trigger_type: str  # breakout | pullback
    entry_price: float
    triggered_at: datetime
    rationale: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RankBreakdown:
    """Transparent deterministic signal score (0-100) and rank bucket."""

    score: float
    rank: str  # strong | medium | low
    rationale: str
    components: dict[str, float] = field(default_factory=dict)


def make_setup_id(ticker: str, strategy_id: str, detected_at: datetime) -> str:
    raw = f"setup|{ticker}|{strategy_id}|{detected_at.date().isoformat()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def make_signal_id(ticker: str, strategy_id: str, triggered_at: datetime) -> str:
    raw = f"signal|{ticker}|{strategy_id}|{triggered_at.strftime('%Y-%m-%dT%H:%M')}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def score_and_rank(
    bar: pd.Series,
    meta: dict[str, Any],
    trigger_metrics: dict[str, Any] | None = None,
) -> RankBreakdown:
    """Deterministic 0-100 ranking rubric with plain-English rationale.

    Components:
      - Volume confirmation (RVOL): up to 30 pts
      - Ichimoku Cloud alignment:   up to 25 pts
      - Bollinger Band regime:      up to 15 pts
      - Meme / small-cap fuel:      up to 15 pts
      - Trigger candle quality:     up to 15 pts
    """
    trigger_metrics = trigger_metrics or {}
    reasons: list[str] = []
    components: dict[str, float] = {}

    # 1. Volume confirmation (0-30)
    rvol = float(trigger_metrics.get("rvol", bar.get("rvol", 0.0)) or 0.0)
    if pd.isna(rvol):
        rvol = 0.0
    if rvol >= 4.0:
        vol_pts = 30.0
    elif rvol >= 2.5:
        vol_pts = 24.0
    elif rvol >= 1.8:
        vol_pts = 18.0
    elif rvol >= 1.3:
        vol_pts = 12.0
    else:
        vol_pts = 5.0
    components["volume"] = vol_pts
    reasons.append(f"Volume RVOL={rvol:.1f}x ({vol_pts:.0f}/30)")

    # 2. Ichimoku alignment (0-25)
    ichi_pts = 0.0
    ichi_notes: list[str] = []
    pvc = str(bar.get("price_vs_cloud", "unknown"))
    if pvc == "above":
        ichi_pts += 12.0
        ichi_notes.append("above cloud")
    elif pvc == "inside":
        ichi_pts += 6.0
        ichi_notes.append("inside cloud")
    if bool(bar.get("cloud_bullish", False)):
        ichi_pts += 5.0
        ichi_notes.append("bullish cloud")
    tenkan = bar.get("tenkan_sen")
    kijun = bar.get("kijun_sen")
    if pd.notna(tenkan) and pd.notna(kijun) and float(tenkan) > float(kijun):
        ichi_pts += 5.0
        ichi_notes.append("Tenkan>Kijun")
    if bool(bar.get("chikou_above_past_price", False)):
        ichi_pts += 3.0
        ichi_notes.append("Chikou bullish")
    components["ichimoku"] = ichi_pts
    reasons.append(f"Ichimoku {', '.join(ichi_notes) or 'neutral'} ({ichi_pts:.0f}/25)")

    # 3. Bollinger regime (0-15)
    bb_pts = 0.0
    pct_b = bar.get("bb_pct_b")
    bw_rank = trigger_metrics.get("setup_bw_rank", bar.get("bb_bw_rank"))
    if pd.notna(bw_rank) and float(bw_rank) <= 0.30:
        bb_pts += 8.0
    if pd.notna(pct_b):
        pb = float(pct_b)
        if 0.65 <= pb <= 1.25:
            bb_pts += 7.0
        elif 0.40 <= pb < 0.65:
            bb_pts += 5.0
        elif pb > 1.25:
            bb_pts += 4.0
    components["bollinger"] = bb_pts
    reasons.append(f"Bollinger regime ({bb_pts:.0f}/15)")

    # 4. Meme / small-cap fuel (0-15)
    meme_pts = 0.0
    meme_notes: list[str] = []
    tier = str(meta.get("market_cap_tier", "unknown"))
    if tier in {"micro", "small"}:
        meme_pts += 6.0
        meme_notes.append(f"{tier}-cap")
    elif tier == "mid":
        meme_pts += 3.0
        meme_notes.append("mid-cap")

    short_pct = meta.get("short_percent_of_float")
    if pd.notna(short_pct):
        sp = float(short_pct)
        if sp >= 0.15:
            meme_pts += 6.0
            meme_notes.append(f"short {sp:.0%}")
        elif sp >= 0.08:
            meme_pts += 3.0
            meme_notes.append(f"short {sp:.0%}")

    float_shares = meta.get("float_shares")
    if pd.notna(float_shares) and 0 < float(float_shares) <= 30_000_000:
        meme_pts += 3.0
        meme_notes.append("tight float")
    components["meme_fuel"] = meme_pts
    reasons.append(f"Profile {', '.join(meme_notes) or 'standard'} ({meme_pts:.0f}/15)")

    # 5. Trigger bar quality (0-15)
    o = float(bar.get("open", 0.0) or 0.0)
    h = float(bar.get("high", 0.0) or 0.0)
    l = float(bar.get("low", 0.0) or 0.0)
    c = float(bar.get("close", 0.0) or 0.0)
    bar_pts = 0.0
    if c > o:
        bar_pts += 6.0
    if h > l:
        close_pos = (c - l) / (h - l)
        if close_pos >= 0.75:
            bar_pts += 9.0
        elif close_pos >= 0.55:
            bar_pts += 6.0
        elif close_pos >= 0.35:
            bar_pts += 3.0
    components["bar_quality"] = bar_pts
    reasons.append(f"Trigger candle ({bar_pts:.0f}/15)")

    total = round(sum(components.values()), 1)
    if total >= 72.0:
        rank = "strong"
    elif total >= 48.0:
        rank = "medium"
    else:
        rank = "low"

    return RankBreakdown(
        score=total,
        rank=rank,
        rationale=f"Score {total:.0f}/100 ({rank}): " + "; ".join(reasons),
        components=components,
    )


class BaseStrategy(ABC):
    """Plugin interface for all two-stage (Latent Setup -> Actionable Trigger) strategies."""

    strategy_id: str
    display_name: str = ""
    version: str
    trigger_type: str  # breakout | pullback
    universe_mode: str = "standard"  # standard | meme_ignition
    setup_validity_days: int = 5  # trading days (~calendar days * 1.4)

    @abstractmethod
    def detect_setup(
        self,
        ticker: str,
        ind_df: pd.DataFrame,
        meta: dict[str, Any],
    ) -> SetupCandidate | None:
        """Evaluate the latest row of `ind_df` for a Stage 2 latent setup."""

    @abstractmethod
    def check_trigger(
        self,
        setup: SetupCandidate,
        ind_df: pd.DataFrame,
        meta: dict[str, Any],
        intraday_bar: dict[str, Any] | None = None,
    ) -> TriggerResult | None:
        """Check whether an active Stage 2 setup has fired its Stage 3 trigger."""

    def is_invalidated(self, setup: SetupCandidate, latest_bar: pd.Series) -> bool:
        """Optional override: return True if price broke the setup thesis before triggering."""
        return False
