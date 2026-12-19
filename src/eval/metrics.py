"""The four RAGAS-core metrics, computed from the ``llm.judge`` primitives."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from common.io import stable_float
from common.text import split_sentences
from common.types import METRIC_NAMES, MetricName, QueryType, ScoredChunk
from llm.judge import Judge

__all__ = [
    "CONTEXT_SEPARATOR",
    "MetricSummary",
    "ScoredQuery",
    "answer_relevancy",
    "claims",
    "compute_metrics",
    "context_precision",
    "context_recall",
    "context_text",
    "faithfulness",
    "summarise",
    "worst_metric",
]

CONTEXT_SEPARATOR = "\n\n"


class ScoredQuery(Protocol):
    """The minimum surface :func:`summarise` needs from one evaluated query."""

    @property
    def query_type(self) -> QueryType: ...

    @property
    def abstained(self) -> bool: ...

    @property
    def metrics(self) -> Mapping[MetricName, float | None]: ...


def claims(text: str) -> tuple[str, ...]:
    """Split ``text`` into non-empty claims (sentences), in order."""
    return tuple(
        sentence for sentence in (part.strip() for part in split_sentences(text)) if sentence
    )


def context_text(chunks: Sequence[ScoredChunk]) -> str:
    """Join retrieved chunk texts with blank lines, in retrieval (rank) order."""
    return CONTEXT_SEPARATOR.join(chunk.text for chunk in chunks)


def _unit(value: float) -> float:
    """Clamp a judge score to ``[0, 1]`` and reject non-finite values."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"judge returned a non-finite score: {value!r}")
    return min(1.0, max(0.0, number))


def _mean(values: Sequence[float]) -> float | None:
    """Arithmetic mean, or ``None`` for an empty sample (never ``0.0``)."""
    if not values:
        return None
    return sum(values) / len(values)


def worst_metric(
    metrics: Mapping[MetricName, float | None],
) -> tuple[MetricName | None, float | None]:
    """Lowest defined metric and its value; ties keep the first :data:`METRIC_NAMES` entry."""
    chosen: MetricName | None = None
    chosen_value: float | None = None
    for metric in METRIC_NAMES:
        value = metrics.get(metric)
        if value is None:
            continue
        if chosen_value is None or value < chosen_value:
            chosen = metric
            chosen_value = value
    return chosen, chosen_value


def faithfulness(
    judge: Judge,
    answer_text: str,
    chunks: Sequence[ScoredChunk],
    *,
    abstained: bool,
) -> float | None:
    """Mean support of the answer's claims by the retrieved context (§ module docstring)."""
    if abstained:
        return None
    answer_claims = claims(answer_text)
    if not answer_claims:
        return None
    context = context_text(chunks)
    return _mean([_unit(judge.support(claim, context).score) for claim in answer_claims])


def answer_relevancy(
    judge: Judge,
    question: str,
    answer_text: str,
    *,
    abstained: bool,
    is_answerable: bool,
) -> float | None:
    """Relevance of the answer to the question; ``0.0`` for an avoidable abstention."""
    if not is_answerable:
        return None
    if abstained:
        return 0.0
    return _unit(judge.relevance(question, answer_text).score)


def context_precision(
    judge: Judge,
    reference_answer: str,
    chunks: Sequence[ScoredChunk],
    *,
    is_answerable: bool,
) -> float | None:
    """RAGAS weighted context precision over the retrieved chunks in rank order."""
    if not is_answerable:
        return None
    if not chunks:
        return None
    values = [_unit(judge.usefulness(reference_answer, chunk.text).score) for chunk in chunks]
    total = sum(values)
    if total == 0.0:
        return 0.0
    hits = 0
    weighted = 0.0
    for rank, value in enumerate(values, start=1):
        if value > 0.0:
            hits += 1
        weighted += (hits / rank) * value
    return weighted / total


def context_recall(
    judge: Judge,
    reference_answer: str,
    chunks: Sequence[ScoredChunk],
    *,
    is_answerable: bool,
) -> float | None:
    """Mean support of the reference answer's claims by the retrieved context."""
    if not is_answerable:
        return None
    reference_claims = claims(reference_answer)
    if not reference_claims:
        return None
    context = context_text(chunks)
    return _mean([_unit(judge.support(claim, context).score) for claim in reference_claims])


def compute_metrics(
    judge: Judge,
    *,
    question: str,
    answer_text: str,
    reference_answer: str,
    abstained: bool,
    is_answerable: bool,
    chunks: Sequence[ScoredChunk],
) -> dict[MetricName, float | None]:
    """All four metrics for one query, keyed by :data:`common.types.METRIC_NAMES`."""
    return {
        "faithfulness": faithfulness(judge, answer_text, chunks, abstained=abstained),
        "answer_relevancy": answer_relevancy(
            judge,
            question,
            answer_text,
            abstained=abstained,
            is_answerable=is_answerable,
        ),
        "context_precision": context_precision(
            judge, reference_answer, chunks, is_answerable=is_answerable
        ),
        "context_recall": context_recall(
            judge, reference_answer, chunks, is_answerable=is_answerable
        ),
    }


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """One segment's four means plus the question counts that back them."""

    values: Mapping[MetricName, float | None]
    n_questions: int
    n_unanswerable: int = 0
    abstention_accuracy: float | None = None

    def value(self, metric: MetricName) -> float | None:
        """One metric's value, ``None`` when undefined for this segment."""
        return self.values.get(metric)

    def to_dict(self, *, include_abstention: bool | None = None) -> dict[str, Any]:
        """JSON-ready form: 6dp floats per schema §0, ``None`` stays ``null``."""
        payload: dict[str, Any] = {}
        for metric in METRIC_NAMES:
            value = self.values.get(metric)
            payload[metric] = None if value is None else stable_float(value)
        payload["n_questions"] = self.n_questions
        if include_abstention is None:
            include_abstention = self.n_unanswerable > 0
        if include_abstention:
            payload["abstention_accuracy"] = (
                None if self.abstention_accuracy is None else stable_float(self.abstention_accuracy)
            )
        return payload


def summarise(entries: Sequence[ScoredQuery]) -> MetricSummary:
    """Aggregate one segment: per-metric means over defined values, plus abstention accuracy."""
    values: dict[MetricName, float | None] = {}
    for metric in METRIC_NAMES:
        present: list[float] = []
        for entry in entries:
            value = entry.metrics.get(metric)
            if value is not None:
                present.append(value)
        values[metric] = _mean(present)

    unanswerable = [entry for entry in entries if entry.query_type is QueryType.UNANSWERABLE]
    abstention_accuracy = (
        sum(1 for entry in unanswerable if entry.abstained) / len(unanswerable)
        if unanswerable
        else None
    )
    return MetricSummary(
        values=values,
        n_questions=len(entries),
        n_unanswerable=len(unanswerable),
        abstention_accuracy=abstention_accuracy,
    )
