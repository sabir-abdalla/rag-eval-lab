"""Stage-by-stage diagnosis of a query."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

from common.config import Settings
from common.io import stable_float
from common.types import (
    FailureReason,
    FirstFailureStage,
    ScoredChunk,
    StageName,
    sha256_text,
)

__all__ = [
    "SCHEMA_VERSION",
    "DiagnoseResult",
    "DiagnosticPipeline",
    "EvidenceDiagnosis",
    "StageResults",
    "classify_failure",
    "diagnose",
]

SCHEMA_VERSION: Final[str] = "1.0"

_STAGE_ORDER: Final[tuple[StageName, ...]] = ("dense", "sparse", "fused", "reranked")

_CHUNK_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[^/]+/(doc_[0-9a-f]{12})/\d{4}$")


@dataclass(frozen=True, slots=True)
class StageResults:
    """Output of one pipeline pass: the four stage lists plus the effective ablation flag."""

    dense: tuple[ScoredChunk, ...]
    sparse: tuple[ScoredChunk, ...]
    fused: tuple[ScoredChunk, ...]
    reranked: tuple[ScoredChunk, ...]
    rerank_enabled: bool


class DiagnosticPipeline(Protocol):
    """The slice of :class:`retrieval.pipeline.RetrievalPipeline` that diagnose needs."""

    @property
    def settings(self) -> Settings: ...

    def search_stages(self, query: str, *, rerank_enabled: bool | None = None) -> StageResults: ...


@dataclass(frozen=True, slots=True)
class EvidenceDiagnosis:
    """The §5 ``evidence`` block."""

    is_answerable: bool
    expected_chunk_ids: tuple[str, ...]
    expected_doc_ids: tuple[str, ...]
    stage_hit: Mapping[str, bool]
    stage_rank: Mapping[str, int | None]
    first_failure_stage: FirstFailureStage | None
    failure_reason: FailureReason


@dataclass(frozen=True, slots=True)
class DiagnoseResult:
    """A full §5 diagnose result."""

    query: str
    query_id: str | None
    stages: StageResults
    k_dense: int
    k_sparse: int
    k_fused: int
    k_rerank: int
    k_rrf: int
    evidence: EvidenceDiagnosis

    timings_ms: None = None

    @property
    def rerank_enabled(self) -> bool:
        """Ablation state that actually produced the ``reranked`` stage."""
        return self.stages.rerank_enabled

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the exact §5 JSON shape (scores rounded to 6dp)."""
        evidence = self.evidence
        return {
            "schema_version": SCHEMA_VERSION,
            "query": self.query,
            "query_id": self.query_id,
            "stages": {
                "dense": {
                    "k": self.k_dense,
                    "results": _results_payload(self.stages.dense),
                },
                "sparse": {
                    "k": self.k_sparse,
                    "results": _results_payload(self.stages.sparse),
                },
                "fused": {
                    "k": self.k_fused,
                    "k_rrf": self.k_rrf,
                    "results": _results_payload(self.stages.fused),
                },
                "reranked": {
                    "k": self.k_rerank,
                    "enabled": self.stages.rerank_enabled,
                    "results": _results_payload(self.stages.reranked),
                },
            },
            "evidence": {
                "is_answerable": evidence.is_answerable,
                "expected_chunk_ids": list(evidence.expected_chunk_ids),
                "expected_doc_ids": list(evidence.expected_doc_ids),
                "stage_hit": dict(evidence.stage_hit),
                "stage_rank": dict(evidence.stage_rank),
                "first_failure_stage": evidence.first_failure_stage,
                "failure_reason": evidence.failure_reason,
            },
            "ablation": {"rerank_enabled": self.stages.rerank_enabled},
            "timings_ms": self.timings_ms,
        }


def _result_payload(result: ScoredChunk) -> dict[str, Any]:
    return {
        "chunk_id": result.chunk_id,
        "doc_id": result.doc_id,
        "rank": result.rank,
        "score": stable_float(result.score),
        "text_sha256": sha256_text(result.text),
    }


def _results_payload(results: Sequence[ScoredChunk]) -> list[dict[str, Any]]:
    return [_result_payload(result) for result in results]


def _stage_hits(
    stages: StageResults, expected: frozenset[str], settings: Settings
) -> tuple[dict[str, bool], dict[str, int | None]]:
    """Per-stage ``(hit, best rank)`` for the expected chunks, honouring each stage's k."""
    stage_lists: dict[StageName, tuple[ScoredChunk, ...]] = {
        "dense": stages.dense,
        "sparse": stages.sparse,
        "fused": stages.fused,
        "reranked": stages.reranked,
    }
    stage_ks: dict[StageName, int] = {
        "dense": settings.top_k_dense,
        "sparse": settings.top_k_sparse,
        "fused": settings.top_k_fused,
        "reranked": settings.top_k_rerank,
    }
    hit: dict[str, bool] = {}
    rank: dict[str, int | None] = {}
    for stage in _STAGE_ORDER:
        best: int | None = None
        for result in stage_lists[stage]:
            if (
                result.chunk_id in expected
                and result.rank <= stage_ks[stage]
                and (best is None or result.rank < best)
            ):
                best = result.rank
        hit[stage] = best is not None
        rank[stage] = best
    return hit, rank


def _doc_ids_from_chunk_ids(chunk_ids: Iterable[str]) -> tuple[str, ...]:
    """Derive expected ``doc_id``s from canonical chunk IDs (``<strategy>/<doc>/<ord>``)."""
    doc_ids: set[str] = set()
    for chunk_id in chunk_ids:
        match = _CHUNK_ID_RE.match(chunk_id)
        if match is not None:
            doc_ids.add(match.group(1))
    return tuple(sorted(doc_ids))


def classify_failure(
    *, is_answerable: bool, has_expected_chunks: bool, stage_hit: Mapping[str, bool]
) -> tuple[FailureReason, FirstFailureStage | None]:
    """Apply schema §5.1 in order; first match wins."""
    hit_dense = stage_hit.get("dense", False)
    hit_sparse = stage_hit.get("sparse", False)
    hit_fused = stage_hit.get("fused", False)
    hit_reranked = stage_hit.get("reranked", False)

    if not is_answerable:
        return "not_applicable", None
    if not has_expected_chunks:
        return "no_evidence_defined", None
    if hit_reranked:
        return "success", None
    if hit_fused:
        return "reranker_filtered", "rerank"
    if not hit_dense and not hit_sparse:
        return "retrieval_miss", "dense+sparse"
    if not hit_dense:
        return "dense_miss", "dense"
    if not hit_sparse:
        return "sparse_miss", "sparse"

    if not hit_fused:
        return "fusion_lost", "fusion"
    raise RuntimeError(  # pragma: no cover - every §5.1 case is consumed above
        "unreachable: both retrievers hit, fused hit, but reranked hit/miss was not classified"
    )


def diagnose(
    query: str,
    *,
    expected_chunk_ids: Iterable[str] = (),
    is_answerable: bool = True,
    query_id: str | None = None,
    rerank_enabled: bool | None = None,
    pipeline: DiagnosticPipeline | None = None,
    settings: Settings | None = None,
) -> DiagnoseResult:
    """Run the retrieval funnel for one query and attribute the outcome."""
    if pipeline is None:
        raise ValueError(
            "diagnose() requires a built RetrievalPipeline: there is no corpus to search "
            "otherwise. Build one with RetrievalPipeline.build(chunks, settings=...) and "
            "pass it as pipeline=..."
        )

    pipeline_settings = pipeline.settings
    if rerank_enabled is None:
        effective_rerank = (
            pipeline_settings.rerank_enabled if settings is None else settings.rerank_enabled
        )
    else:
        effective_rerank = rerank_enabled

    stages = pipeline.search_stages(query, rerank_enabled=effective_rerank)

    expected = tuple(sorted(set(expected_chunk_ids)))
    expected_set = frozenset(expected)
    stage_hit, stage_rank = _stage_hits(stages, expected_set, pipeline_settings)
    failure_reason, first_failure_stage = classify_failure(
        is_answerable=is_answerable,
        has_expected_chunks=bool(expected),
        stage_hit=stage_hit,
    )

    return DiagnoseResult(
        query=query,
        query_id=query_id,
        stages=stages,
        k_dense=pipeline_settings.top_k_dense,
        k_sparse=pipeline_settings.top_k_sparse,
        k_fused=pipeline_settings.top_k_fused,
        k_rerank=pipeline_settings.top_k_rerank,
        k_rrf=pipeline_settings.rrf_k,
        evidence=EvidenceDiagnosis(
            is_answerable=is_answerable,
            expected_chunk_ids=expected,
            expected_doc_ids=_doc_ids_from_chunk_ids(expected),
            stage_hit=stage_hit,
            stage_rank=stage_rank,
            first_failure_stage=first_failure_stage,
            failure_reason=failure_reason,
        ),
    )
