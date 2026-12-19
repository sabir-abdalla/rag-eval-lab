"""Failure clustering and case extraction for an evaluation run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Protocol, cast

from common.io import stable_float
from common.types import MetricName, QueryType
from eval.metrics import worst_metric

__all__ = [
    "DEFAULT_TOP_N",
    "FAILURE_CLUSTERS",
    "FAILURE_PATTERNS",
    "FAILURE_THRESHOLD",
    "MIN_CASES_PER_CLUSTER",
    "FailureCase",
    "HasFailures",
    "classify_cluster",
    "pull_failures",
]

FAILURE_THRESHOLD: Final[float] = 0.5

MIN_CASES_PER_CLUSTER: Final[int] = 2

DEFAULT_TOP_N: Final[int] = 3

FAILURE_CLUSTERS: Final[tuple[str, ...]] = (
    "retrieval_miss",
    "reranker_filtered",
    "cross_document_synthesis",
    "chunk_boundary_truncation",
    "exact_term_loss",
    "unnecessary_abstention",
    "false_confidence",
)

FAILURE_PATTERNS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "retrieval_miss": "first_stage_recall_gap",
        "reranker_filtered": "reranker_dropped_evidence",
        "cross_document_synthesis": "multi_document_merge_gap",
        "chunk_boundary_truncation": "chunk_boundary_truncation",
        "exact_term_loss": "exact_token_loss",
        "unnecessary_abstention": "over_abstention",
        "false_confidence": "unfounded_confidence",
    }
)

_RETRIEVAL_REASONS: Final[frozenset[str]] = frozenset(
    {"retrieval_miss", "dense_miss", "sparse_miss", "fusion_lost"}
)


class FailureQuery(Protocol):
    """The per-query surface this module needs (``eval.ragas_runner.QueryResult``)."""

    @property
    def qid(self) -> str: ...

    @property
    def query_type(self) -> QueryType: ...

    @property
    def abstained(self) -> bool: ...

    @property
    def metrics(self) -> Mapping[MetricName, float | None]: ...

    @property
    def diagnose(self) -> Mapping[str, Any]: ...

    @property
    def retrieved_chunk_ids(self) -> tuple[str, ...]: ...

    @property
    def retrieved_doc_ids(self) -> tuple[str, ...]: ...

    @property
    def answer(self) -> str: ...

    @property
    def reference_answer(self) -> str: ...


class HasFailures(Protocol):
    """Anything carrying evaluated queries (:class:`eval.ragas_runner.EvalRun`)."""

    @property
    def per_query(self) -> Sequence[FailureQuery]: ...


@dataclass(frozen=True, slots=True)
class FailureCase:
    """One representative failure with the evidence needed to diagnose it."""

    cluster: str
    qid: str
    query_type: QueryType
    worst_metric: MetricName | None
    worst_value: float | None
    stage_diagnosis: str
    pattern: str
    trace: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form matching schema §6 ``failures[]`` (6dp values)."""
        return {
            "cluster": self.cluster,
            "qid": self.qid,
            "query_type": self.query_type.value,
            "worst_metric": self.worst_metric,
            "worst_value": (None if self.worst_value is None else stable_float(self.worst_value)),
            "stage_diagnosis": self.stage_diagnosis,
            "pattern": self.pattern,
            "trace": deepcopy(dict(self.trace)),
        }


def _evidence(query: FailureQuery) -> Mapping[str, Any]:
    """The §5 ``evidence`` object embedded in the query's diagnose block."""
    raw = query.diagnose.get("evidence")
    if isinstance(raw, Mapping):
        return cast(Mapping[str, Any], raw)
    return {}


def _failure_reason(query: FailureQuery) -> str:
    """The embedded ``diagnose.evidence.failure_reason``, or ``"unknown"`` if malformed."""
    raw = _evidence(query).get("failure_reason")
    return raw if isinstance(raw, str) else "unknown"


def _expected_chunk_ids(query: FailureQuery) -> tuple[str, ...]:
    """Expected chunk IDs from the embedded diagnose block (empty for unanswerable)."""
    raw = _evidence(query).get("expected_chunk_ids")
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(item for item in raw if isinstance(item, str))


def classify_cluster(query: FailureQuery) -> str | None:
    """The single cluster ``query`` belongs to, or ``None`` (rules in module docstring)."""
    if query.query_type is QueryType.UNANSWERABLE:
        return None if query.abstained else "false_confidence"
    if query.abstained:
        return "unnecessary_abstention"

    _, worst = worst_metric(query.metrics)
    if worst is None or worst >= FAILURE_THRESHOLD:
        return None

    reason = _failure_reason(query)
    if reason == "reranker_filtered":
        return "reranker_filtered"
    if reason in _RETRIEVAL_REASONS:
        return "retrieval_miss"

    expected = _expected_chunk_ids(query)
    if len(expected) > 1 and not set(expected).issubset(query.retrieved_chunk_ids):
        return "chunk_boundary_truncation"
    if query.query_type is QueryType.SYNTHESIS:
        return "cross_document_synthesis"
    if query.query_type is QueryType.EXACT_TERM:
        return "exact_term_loss"
    return None


def _severity_key(query: FailureQuery) -> tuple[int, float, str]:
    """Most severe first: defined metrics before undefined, then lowest value, then qid."""
    _, worst = worst_metric(query.metrics)
    return (0 if worst is not None else 1, 1.0 if worst is None else worst, query.qid)


def _trace(query: FailureQuery) -> dict[str, Any]:
    """Everything needed to re-diagnose the case without re-running retrieval."""
    return {
        "diagnose": deepcopy(dict(query.diagnose)),
        "retrieved_chunk_ids": list(query.retrieved_chunk_ids),
        "retrieved_doc_ids": list(query.retrieved_doc_ids),
        "answer": query.answer,
        "reference_answer": query.reference_answer,
        "is_answerable": query.query_type is not QueryType.UNANSWERABLE,
        "abstained": query.abstained,
    }


def _case(cluster: str, query: FailureQuery) -> FailureCase:
    worst_name, worst_value = worst_metric(query.metrics)
    return FailureCase(
        cluster=cluster,
        qid=query.qid,
        query_type=query.query_type,
        worst_metric=worst_name,
        worst_value=worst_value,
        stage_diagnosis=_failure_reason(query),
        pattern=FAILURE_PATTERNS[cluster],
        trace=_trace(query),
    )


def pull_failures(eval_run: HasFailures, top_n: int = DEFAULT_TOP_N) -> list[FailureCase]:
    """Select up to ``top_n`` representative cases for every non-empty cluster."""
    if top_n < MIN_CASES_PER_CLUSTER:
        raise ValueError(
            f"top_n must be >= {MIN_CASES_PER_CLUSTER}: schema §6 requires at least "
            f"{MIN_CASES_PER_CLUSTER} cases per non-empty cluster, got {top_n}"
        )

    candidates: dict[str, list[FailureQuery]] = {}
    for query in eval_run.per_query:
        cluster = classify_cluster(query)
        if cluster is None:
            continue
        candidates.setdefault(cluster, []).append(query)

    cases: list[FailureCase] = []
    for cluster in FAILURE_CLUSTERS:
        members = candidates.get(cluster, [])
        if len(members) < MIN_CASES_PER_CLUSTER:
            continue
        members.sort(key=_severity_key)
        cases.extend(_case(cluster, query) for query in members[:top_n])

    cases.sort(key=lambda case: (case.cluster, case.qid))
    return cases
