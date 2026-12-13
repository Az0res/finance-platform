"""Plugin registry for signal strategies."""
from __future__ import annotations

from platform_core.config import AppConfig
from platform_core.strategies.base import BaseStrategy
from platform_core.strategies.derek_autoreg import DerekAutoregForecast
from platform_core.strategies.meme_ignition import MemeIgnitionBreakout
from platform_core.strategies.post_surge_pullback import PostSurgePullback
from platform_core.strategies.squeeze_breakout import SqueezeAccumulationBreakout

STRATEGY_CLASSES: dict[str, type[BaseStrategy]] = {
    SqueezeAccumulationBreakout.strategy_id: SqueezeAccumulationBreakout,
    PostSurgePullback.strategy_id: PostSurgePullback,
    MemeIgnitionBreakout.strategy_id: MemeIgnitionBreakout,
    DerekAutoregForecast.strategy_id: DerekAutoregForecast,
}


def get_strategy(strategy_id: str) -> BaseStrategy:
    if strategy_id not in STRATEGY_CLASSES:
        available = ", ".join(sorted(STRATEGY_CLASSES))
        raise KeyError(f"Unknown strategy '{strategy_id}'. Available: {available}")
    return STRATEGY_CLASSES[strategy_id]()


def get_enabled_strategies(cfg: AppConfig) -> list[BaseStrategy]:
    enabled = cfg.strategies.get("enabled", list(STRATEGY_CLASSES.keys()))
    return [get_strategy(sid) for sid in enabled]


def get_strategy_display_name(strategy_id: str) -> str:
    """Return human-friendly strategy name for UI display."""
    cls = STRATEGY_CLASSES.get(strategy_id)
    if cls is not None and getattr(cls, "display_name", ""):
        return cls.display_name
    return str(strategy_id).replace("_", " ").title()
