"""Modular strategy plugins for the two-stage Setup -> Trigger signal engine."""
from platform_core.strategies.base import BaseStrategy, RankBreakdown, SetupCandidate, TriggerResult
from platform_core.strategies.registry import get_enabled_strategies, get_strategy

__all__ = [
    "BaseStrategy",
    "RankBreakdown",
    "SetupCandidate",
    "TriggerResult",
    "get_enabled_strategies",
    "get_strategy",
]
