"""Per-``query_type`` segmentation of an evaluation run."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from common.types import QueryType
from eval.metrics import MetricSummary, ScoredQuery, summarise

__all__ = [
    "HasPerQuery",
    "MetricSummary",
    "segment",
]


class HasPerQuery(Protocol):
    """Anything carrying evaluated queries: :class:`eval.ragas_runner.EvalRun` in practice."""

    @property
    def per_query(self) -> Sequence[ScoredQuery]: ...


def segment(eval_run: HasPerQuery) -> dict[QueryType, MetricSummary]:
    """Group ``eval_run.per_query`` by ``query_type`` and summarise each group."""
    grouped: dict[QueryType, list[ScoredQuery]] = {query_type: [] for query_type in QueryType}
    for query in eval_run.per_query:
        grouped[query.query_type].append(query)
    return {query_type: summarise(grouped[query_type]) for query_type in QueryType}
