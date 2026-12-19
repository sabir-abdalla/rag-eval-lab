"""Cost and latency instrumentation for ``rag-eval-lab``."""

from __future__ import annotations

from typing import Any

from obs.aggregate import LatencyCostSummary, aggregate
from obs.cost import (
    CostBreakdown,
    EmbeddingRates,
    LlmRates,
    Pricing,
    RerankRates,
    TokenUsage,
    UnknownModelError,
    estimate_cost,
    load_pricing,
    round_money,
)
from obs.timer import StageStats, StageTimer, Stopwatch, percentile, timed

__all__ = [
    "CostBreakdown",
    "EmbeddingRates",
    "LatencyCostSummary",
    "LlmRates",
    "Pricing",
    "RerankRates",
    "StageStats",
    "StageTimer",
    "Stopwatch",
    "TokenUsage",
    "UnknownModelError",
    "aggregate",
    "estimate_cost",
    "load_pricing",
    "main",
    "percentile",
    "round_money",
    "timed",
]


def __getattr__(name: str) -> Any:
    """Export the CLI entry point lazily."""
    if name == "main":
        from obs.tradeoff import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
