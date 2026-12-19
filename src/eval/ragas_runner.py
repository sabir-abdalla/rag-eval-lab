"""Run the golden set through retrieval + generation and produce a schema §6 run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Final, Protocol

from common.config import Settings
from common.io import canonical_hash, stable_float
from common.types import METRIC_NAMES, MetricName, QueryType, ScoredChunk
from eval.failure_pull import FailureCase, pull_failures
from eval.golden import GoldenDataset
from eval.metrics import MetricSummary, compute_metrics, summarise, worst_metric
from eval.segment import segment
from llm.generate import answer_question
from llm.judge import Judge, get_judge
from llm.tokenizer import count_tokens
from obs.cost import Pricing, TokenUsage, estimate_cost, load_pricing, round_money
from obs.timer import timed

__all__ = [
    "PIPELINE_NAME",
    "SCHEMA_VERSION",
    "CostUsd",
    "DiagnosisLike",
    "EvalPipeline",
    "EvalRun",
    "LatencyMs",
    "QueryResult",
    "StageResultsLike",
    "TokenCounts",
    "run_evaluation",
]

SCHEMA_VERSION: Final[str] = "1.0"

PIPELINE_NAME: Final[str] = "pipeline"

_STAGE_ORDER: Final[tuple[str, ...]] = ("dense", "sparse", "fused", "reranked")


class StageResultsLike(Protocol):
    """The stage lists of a diagnose result (``retrieval.diagnose.StageResults``)."""

    @property
    def dense(self) -> Sequence[ScoredChunk]: ...

    @property
    def sparse(self) -> Sequence[ScoredChunk]: ...

    @property
    def fused(self) -> Sequence[ScoredChunk]: ...

    @property
    def reranked(self) -> Sequence[ScoredChunk]: ...

    @property
    def rerank_enabled(self) -> bool: ...


class DiagnosisLike(Protocol):
    """The diagnose surface consumed by the evaluation runner (``retrieval.diagnose.DiagnoseResult``)."""

    @property
    def stages(self) -> StageResultsLike: ...

    def to_dict(self) -> dict[str, Any]: ...


class EvalPipeline(Protocol):
    """The retrieval surface consumed by the evaluation runner (``retrieval.pipeline.RetrievalPipeline``)."""

    def run(self, query: str, query_id: str | None = None) -> DiagnosisLike: ...


@dataclass(frozen=True, slots=True)
class LatencyMs:
    """Wall-clock milliseconds for one query."""

    embed: float | None
    retrieve: float | None
    rerank: float | None
    generate: float | None
    total: float | None

    def to_dict(self) -> dict[str, float | None]:
        """JSON-ready form, 6dp per schema §0."""
        return {
            "embed": None if self.embed is None else stable_float(self.embed),
            "retrieve": None if self.retrieve is None else stable_float(self.retrieve),
            "rerank": None if self.rerank is None else stable_float(self.rerank),
            "generate": None if self.generate is None else stable_float(self.generate),
            "total": None if self.total is None else stable_float(self.total),
        }


@dataclass(frozen=True, slots=True)
class TokenCounts:
    """The four token counts schema §6 requires so a cost report is auditable."""

    input_tokens: int
    output_tokens: int
    embedding_tokens: int
    rerank_pairs: int

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "embedding_tokens": self.embedding_tokens,
            "rerank_pairs": self.rerank_pairs,
        }


@dataclass(frozen=True, slots=True)
class CostUsd:
    """USD cost for one query in the four schema §6 buckets."""

    embedding: float
    input: float
    output: float
    rerank: float
    total: float

    def to_dict(self) -> dict[str, float]:
        """JSON-ready form, 8dp per the money convention."""
        return {
            "embedding": round_money(self.embedding),
            "input": round_money(self.input),
            "output": round_money(self.output),
            "rerank": round_money(self.rerank),
            "total": round_money(self.total),
        }


@dataclass(frozen=True, slots=True)
class QueryResult:
    """One ``per_query`` entry of schema §6."""

    qid: str
    query_type: QueryType
    question: str
    answer: str
    reference_answer: str
    abstained: bool
    metrics: Mapping[MetricName, float | None]
    retrieved_chunk_ids: tuple[str, ...]
    retrieved_doc_ids: tuple[str, ...]
    diagnose: Mapping[str, Any]
    latency_ms: LatencyMs
    token_usage: TokenCounts
    cost_usd: CostUsd

    @property
    def worst(self) -> tuple[MetricName | None, float | None]:
        """Lowest defined metric (shared rule with ``failure_pull``)."""
        return worst_metric(self.metrics)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form: exactly the §6 ``per_query`` key set."""
        return {
            "qid": self.qid,
            "query_type": self.query_type.value,
            "question": self.question,
            "answer": self.answer,
            "reference_answer": self.reference_answer,
            "abstained": self.abstained,
            "metrics": {metric: _metric_json(self.metrics.get(metric)) for metric in METRIC_NAMES},
            "retrieved_chunk_ids": list(self.retrieved_chunk_ids),
            "retrieved_doc_ids": list(self.retrieved_doc_ids),
            "diagnose": dict(self.diagnose),
            "latency_ms": self.latency_ms.to_dict(),
            "token_usage": self.token_usage.to_dict(),
            "cost_usd": self.cost_usd.to_dict(),
        }


def _metric_json(value: float | None) -> float | None:
    """Serialise one metric: 6dp float or ``null`` (never NaN/inf, never a sentinel)."""
    return None if value is None else stable_float(value)


@dataclass(frozen=True, slots=True)
class EvalRun:
    """A complete evaluation run that serialises to exactly schema §6."""

    run_id: str
    label: str
    config: Mapping[str, Any]
    overall: MetricSummary
    per_query: tuple[QueryResult, ...]
    generated_at: str
    by_query_type: Mapping[QueryType, MetricSummary] = field(default_factory=dict)
    failures: tuple[FailureCase, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "per_query", tuple(sorted(self.per_query, key=lambda query: query.qid))
        )
        object.__setattr__(
            self,
            "failures",
            tuple(sorted(self.failures, key=lambda case: (case.cluster, case.qid))),
        )
        provided = dict(self.by_query_type)
        missing = [query_type for query_type in QueryType if query_type not in provided]
        if missing:
            computed = segment(self)
            for query_type in missing:
                provided[query_type] = computed[query_type]
            object.__setattr__(self, "by_query_type", provided)

    def summary_for(self, query_type: QueryType) -> MetricSummary:
        """The ``by_query_type`` summary for ``query_type``."""
        return self.by_query_type[query_type]

    def to_dict(self) -> dict[str, Any]:
        """The frozen schema §6 payload (see the module docstring for the shape)."""
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "label": self.label,
            "config": dict(self.config),
            "overall": self.overall.to_dict(include_abstention=True),
            "by_query_type": {
                query_type.value: self.by_query_type[query_type].to_dict(
                    include_abstention=query_type is QueryType.UNANSWERABLE
                )
                for query_type in QueryType
            },
            "per_query": [query.to_dict() for query in self.per_query],
            "failures": [case.to_dict() for case in self.failures],
            "generated_at": self.generated_at,
        }


def _utc_now() -> str:
    """Current UTC time in the ``...Z`` form used by schema §6."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_id(settings: Settings) -> str:
    """``<pipeline>.<seed>.<config_hash:10>``."""
    config_hash = canonical_hash(settings.as_eval_config())
    return f"{PIPELINE_NAME}.{settings.seed}.{config_hash[:10]}"


def _stage_lists(stages: StageResultsLike) -> dict[str, Sequence[ScoredChunk]]:
    return {
        "dense": stages.dense,
        "sparse": stages.sparse,
        "fused": stages.fused,
        "reranked": stages.reranked,
    }


def _stage_ks(payload: Mapping[str, Any]) -> dict[str, int | None]:
    """Per-stage ``k`` from the serialised block, so ``hit`` honours ``rank <= k`` (§5)."""
    stages = payload.get("stages")
    if not isinstance(stages, Mapping):
        return dict.fromkeys(_STAGE_ORDER)
    limits: dict[str, int | None] = {}
    for stage in _STAGE_ORDER:
        entry = stages.get(stage)
        raw = entry.get("k") if isinstance(entry, Mapping) else None
        limits[stage] = raw if isinstance(raw, int) and not isinstance(raw, bool) else None
    return limits


def _evidence_block(
    stages: StageResultsLike,
    *,
    stage_ks: Mapping[str, int | None],
    expected_chunk_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
    is_answerable: bool,
) -> dict[str, Any]:
    """Rebuild the §5 ``evidence`` object for the resolved anchors."""
    from retrieval.diagnose import classify_failure

    expected = frozenset(expected_chunk_ids)
    lists = _stage_lists(stages)
    stage_hit: dict[str, bool] = {}
    stage_rank: dict[str, int | None] = {}
    for stage in _STAGE_ORDER:
        limit = stage_ks.get(stage)
        best: int | None = None
        for chunk in lists[stage]:
            if chunk.chunk_id not in expected:
                continue
            if limit is not None and chunk.rank > limit:
                continue
            if best is None or chunk.rank < best:
                best = chunk.rank
        stage_hit[stage] = best is not None
        stage_rank[stage] = best

    failure_reason, first_failure_stage = classify_failure(
        is_answerable=is_answerable,
        has_expected_chunks=bool(expected_chunk_ids),
        stage_hit=stage_hit,
    )
    return {
        "is_answerable": is_answerable,
        "expected_chunk_ids": list(expected_chunk_ids),
        "expected_doc_ids": list(expected_doc_ids),
        "stage_hit": stage_hit,
        "stage_rank": stage_rank,
        "first_failure_stage": first_failure_stage,
        "failure_reason": failure_reason,
    }


def _diagnose_block(
    diagnosis: DiagnosisLike,
    *,
    expected_chunk_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
    is_answerable: bool,
) -> dict[str, Any]:
    """The pipeline's §5 block with its un-attributable ``evidence`` object replaced."""
    payload = dict(diagnosis.to_dict())
    payload["evidence"] = _evidence_block(
        diagnosis.stages,
        stage_ks=_stage_ks(payload),
        expected_chunk_ids=expected_chunk_ids,
        expected_doc_ids=expected_doc_ids,
        is_answerable=is_answerable,
    )
    return payload


def _price(usage: TokenCounts, *, settings: Settings, pricing: Pricing) -> CostUsd:
    """Price one query, splitting the rerank bucket out of the auditable total."""
    breakdown = estimate_cost(
        TokenUsage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            embedding_tokens=usage.embedding_tokens,
            rerank_pairs=usage.rerank_pairs,
        ),
        model=settings.llm_model,
        embedding_model=settings.embedding_model,
        rerank_model=settings.rerank_model,
        pricing=pricing,
    )
    rerank_usd = round_money(
        breakdown.total_usd - (breakdown.embedding_usd + breakdown.input_usd + breakdown.output_usd)
    )
    total = round_money(
        breakdown.embedding_usd + breakdown.input_usd + breakdown.output_usd + rerank_usd
    )
    return CostUsd(
        embedding=breakdown.embedding_usd,
        input=breakdown.input_usd,
        output=breakdown.output_usd,
        rerank=rerank_usd,
        total=total,
    )


def _retrieved_doc_ids(contexts: Sequence[ScoredChunk]) -> tuple[str, ...]:
    """Distinct ``doc_id``s in retrieval (rank) order."""
    return tuple(dict.fromkeys(chunk.doc_id for chunk in contexts))


def run_evaluation(
    golden: GoldenDataset,
    pipeline: EvalPipeline,
    settings: Settings,
    *,
    label: str = "baseline",
    generated_at: str | None = None,
    judge: Judge | None = None,
) -> EvalRun:
    """Evaluate ``golden`` against ``pipeline`` and return a schema §6 ``EvalRun``."""
    resolved_judge = get_judge(settings) if judge is None else judge
    pricing = load_pricing(settings.pricing_path)

    results: list[QueryResult] = []
    for question in golden.questions:
        resolution = golden.resolutions[question.qid]

        with timed("retrieve") as retrieve_span:
            diagnosis = pipeline.run(question.question, query_id=question.qid)
        retrieve_ms = retrieve_span.elapsed_ms

        stages = diagnosis.stages
        contexts = tuple(stages.reranked)

        with timed("generate") as generate_span:
            answer = answer_question(question.question, contexts, settings)
        generate_ms = generate_span.elapsed_ms

        usage = TokenCounts(
            input_tokens=answer.input_tokens,
            output_tokens=answer.output_tokens,
            embedding_tokens=count_tokens(question.question),
            rerank_pairs=len(stages.fused) if stages.rerank_enabled else 0,
        )

        results.append(
            QueryResult(
                qid=question.qid,
                query_type=question.query_type,
                question=question.question,
                answer=answer.text,
                reference_answer=question.reference_answer,
                abstained=answer.abstained,
                metrics=compute_metrics(
                    resolved_judge,
                    question=question.question,
                    answer_text=answer.text,
                    reference_answer=question.reference_answer,
                    abstained=answer.abstained,
                    is_answerable=question.is_answerable,
                    chunks=contexts,
                ),
                retrieved_chunk_ids=tuple(chunk.chunk_id for chunk in contexts),
                retrieved_doc_ids=_retrieved_doc_ids(contexts),
                diagnose=_diagnose_block(
                    diagnosis,
                    expected_chunk_ids=resolution.expected_chunk_ids,
                    expected_doc_ids=resolution.expected_doc_ids,
                    is_answerable=question.is_answerable,
                ),
                latency_ms=LatencyMs(
                    embed=None,
                    retrieve=retrieve_ms,
                    rerank=None,
                    generate=generate_ms,
                    total=retrieve_ms + generate_ms,
                ),
                token_usage=usage,
                cost_usd=_price(usage, settings=settings, pricing=pricing),
            )
        )

    run = EvalRun(
        run_id=_run_id(settings),
        label=label,
        config=dict(settings.as_eval_config()),
        overall=summarise(results),
        per_query=tuple(results),
        generated_at=_utc_now() if generated_at is None else generated_at,
    )
    return replace(run, failures=tuple(pull_failures(run)))
