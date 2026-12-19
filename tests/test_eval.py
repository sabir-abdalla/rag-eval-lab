"""Tests for ``src/eval`` — the four metrics, segmentation, failure clusters, §6 artefacts."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from common.config import Settings
from common.types import (
    METRIC_NAMES,
    Chunk,
    Evidence,
    GoldenQuestion,
    QueryType,
    ScoredChunk,
    Strategy,
    make_chunk_id,
    make_doc_id,
    sha256_text,
)
from eval.failure_pull import (
    FAILURE_CLUSTERS,
    FAILURE_PATTERNS,
    MIN_CASES_PER_CLUSTER,
    classify_cluster,
    pull_failures,
)
from eval.golden import GoldenAnchorError, GoldenDataset, build_golden, load_golden_questions
from eval.metrics import (
    answer_relevancy,
    claims,
    compute_metrics,
    context_precision,
    context_recall,
    context_text,
    faithfulness,
    summarise,
    worst_metric,
)
from eval.ragas_runner import (
    CostUsd,
    EvalRun,
    LatencyMs,
    QueryResult,
    TokenCounts,
    run_evaluation,
)
from eval.report_writer import (
    EVAL_REPORT_FILENAME,
    metrics_filename,
    render_report,
    write_reports,
)
from eval.segment import segment
from llm.judge import Judgement

GENERATED_AT = "2026-12-11T00:00:00Z"

SETTINGS = Settings(seed=42)

PRICED_SETTINGS = Settings(
    seed=42,
    llm_model="gpt-4o-mini",
    embedding_model="text-embedding-3-small",
    rerank_model="cohere-rerank-3.5",
)


class FakeJudge:
    """A judge whose scores are fixed tables keyed by claim / answer text / chunk text."""

    def __init__(
        self,
        *,
        support: Mapping[str, float] | float = 0.0,
        relevance: Mapping[str, float] | float = 0.0,
        usefulness: Mapping[str, float] | float = 0.0,
    ) -> None:
        self._support = support
        self._relevance = relevance
        self._usefulness = usefulness
        self.support_calls: list[tuple[str, str]] = []
        self.relevance_calls: list[tuple[str, str]] = []
        self.usefulness_calls: list[tuple[str, str]] = []

    @property
    def name(self) -> str:
        return "fake-judge"

    @staticmethod
    def _score(table: Mapping[str, float] | float, key: str) -> float:
        if isinstance(table, Mapping):
            return table.get(key, 0.0)
        return table

    @staticmethod
    def _judgement(score: float) -> Judgement:
        return Judgement(score=min(1.0, max(0.0, score)), label="supported")

    def support(self, claim: str, context: str) -> Judgement:
        self.support_calls.append((claim, context))
        return self._judgement(self._score(self._support, claim))

    def relevance(self, question: str, text: str) -> Judgement:
        self.relevance_calls.append((question, text))
        return self._judgement(self._score(self._relevance, text))

    def usefulness(self, reference_answer: str, chunk_text: str) -> Judgement:
        self.usefulness_calls.append((reference_answer, chunk_text))
        return self._judgement(self._score(self._usefulness, chunk_text))


def _scored(
    text: str,
    *,
    rank: int = 1,
    chunk_id: str = "recursive/doc_000000000000/0000",
) -> ScoredChunk:
    """A reranked ``ScoredChunk`` over ``text`` (only the fields metrics read are used)."""
    return ScoredChunk(
        chunk_id=chunk_id,
        doc_id="doc_000000000000",
        text=text,
        score=1.0,
        rank=rank,
        stage="reranked",
        char_start=0,
        char_end=len(text),
    )


def test_claims_splits_sentences_and_drops_blanks() -> None:
    assert claims("Alpha beta. Gamma delta.") == ("Alpha beta.", "Gamma delta.")
    assert claims("   ") == ()
    assert claims("") == ()


def test_faithfulness_is_mean_support_over_answer_claims() -> None:
    judge = FakeJudge(support={"Alpha beta gamma.": 1.0, "Delta epsilon zeta.": 0.5})
    chunks = [
        _scored("first context text", chunk_id="recursive/doc_000000000000/0000"),
        _scored("second context text", rank=2, chunk_id="recursive/doc_000000000000/0001"),
    ]

    value = faithfulness(judge, "Alpha beta gamma. Delta epsilon zeta.", chunks, abstained=False)

    assert value == pytest.approx(0.75)

    assert judge.support_calls[0][1] == "first context text\n\nsecond context text"
    assert [claim for claim, _ in judge.support_calls] == [
        "Alpha beta gamma.",
        "Delta epsilon zeta.",
    ]


def test_faithfulness_is_null_when_abstained_or_claimless() -> None:
    judge = FakeJudge(support=1.0)
    assert faithfulness(judge, "Anything at all.", [], abstained=True) is None
    assert faithfulness(judge, "   ", [], abstained=False) is None
    assert judge.support_calls == []


def test_answer_relevancy_uses_judge_relevance() -> None:
    judge = FakeJudge(relevance={"The answer.": 0.8})
    assert answer_relevancy(
        judge, "The question?", "The answer.", abstained=False, is_answerable=True
    ) == pytest.approx(0.8)
    assert judge.relevance_calls == [("The question?", "The answer.")]


def test_answer_relevancy_is_zero_for_an_avoidable_abstention() -> None:
    judge = FakeJudge(relevance=1.0)
    assert (
        answer_relevancy(judge, "Q?", "I cannot answer.", abstained=True, is_answerable=True) == 0.0
    )
    assert judge.relevance_calls == []


def test_answer_relevancy_is_null_for_unanswerable_questions() -> None:
    judge = FakeJudge(relevance=1.0)
    assert answer_relevancy(judge, "Q?", "An answer.", abstained=False, is_answerable=False) is None
    assert judge.relevance_calls == []


def test_context_precision_weighted_formula_matches_hand_computation() -> None:
    chunks = [
        _scored("c1", rank=1, chunk_id="recursive/doc_000000000000/0000"),
        _scored("c2", rank=2, chunk_id="recursive/doc_000000000000/0001"),
        _scored("c3", rank=3, chunk_id="recursive/doc_000000000000/0002"),
    ]
    judge = FakeJudge(usefulness={"c1": 1.0, "c2": 0.0, "c3": 0.5})

    value = context_precision(judge, "the reference", chunks, is_answerable=True)

    assert value == pytest.approx(8.0 / 9.0)
    assert [chunk for _, chunk in judge.usefulness_calls] == ["c1", "c2", "c3"]


def test_context_precision_is_rank_sensitive() -> None:
    chunks = [
        _scored("c1", rank=1, chunk_id="recursive/doc_000000000000/0000"),
        _scored("c2", rank=2, chunk_id="recursive/doc_000000000000/0001"),
    ]
    judge = FakeJudge(usefulness={"c1": 0.0, "c2": 1.0})
    assert context_precision(judge, "ref", chunks, is_answerable=True) == pytest.approx(0.5)


def test_context_precision_is_zero_when_no_chunk_is_useful() -> None:
    chunks = [_scored("c1"), _scored("c2", rank=2)]
    assert context_precision(FakeJudge(usefulness=0.0), "ref", chunks, is_answerable=True) == 0.0


def test_context_precision_is_null_for_empty_context_or_unanswerable() -> None:
    chunks = [_scored("c1")]
    judge = FakeJudge(usefulness=1.0)
    assert context_precision(judge, "ref", [], is_answerable=True) is None
    assert context_precision(judge, "ref", chunks, is_answerable=False) is None
    assert judge.usefulness_calls == []


def test_context_recall_is_mean_support_over_reference_claims() -> None:
    judge = FakeJudge(support={"One two three.": 1.0, "Four five six.": 0.25})
    chunks = [_scored("reference evidence", chunk_id="recursive/doc_000000000000/0000")]

    value = context_recall(judge, "One two three. Four five six.", chunks, is_answerable=True)

    assert value == pytest.approx(0.625)
    assert judge.support_calls[0][1] == "reference evidence"


def test_context_recall_is_null_for_unanswerable_or_claimless_reference() -> None:
    judge = FakeJudge(support=1.0)
    chunks = [_scored("evidence")]
    assert context_recall(judge, "Reference.", chunks, is_answerable=False) is None
    assert context_recall(judge, "   ", chunks, is_answerable=True) is None
    assert judge.support_calls == []


def test_compute_metrics_returns_exactly_the_four_finite_metrics() -> None:
    judge = FakeJudge(support=0.5, relevance=0.5, usefulness=0.5)

    metrics = compute_metrics(
        judge,
        question="A question?",
        answer_text="Answer one. Answer two.",
        reference_answer="Reference one.",
        abstained=False,
        is_answerable=True,
        chunks=[_scored("context")],
    )

    assert set(metrics) == set(METRIC_NAMES)
    for value in metrics.values():
        assert value is not None
        assert math.isfinite(value)
        assert 0.0 <= value <= 1.0


def test_compute_metrics_nulls_definedness_rules() -> None:
    judge = FakeJudge(support=0.5, relevance=0.5, usefulness=0.5)
    metrics = compute_metrics(
        judge,
        question="An unanswerable question?",
        answer_text="An answer.",
        reference_answer="The documentation does not say.",
        abstained=False,
        is_answerable=False,
        chunks=[_scored("context")],
    )
    assert metrics["faithfulness"] == pytest.approx(0.5)
    assert metrics["answer_relevancy"] is None
    assert metrics["context_precision"] is None
    assert metrics["context_recall"] is None


def test_context_text_joins_with_blank_lines() -> None:
    assert context_text([_scored("a"), _scored("b", rank=2)]) == "a\n\nb"
    assert context_text([]) == ""


def test_worst_metric_picks_lowest_and_breaks_ties_by_metric_order() -> None:
    metrics = dict.fromkeys(METRIC_NAMES, 0.5)
    assert worst_metric(metrics) == ("faithfulness", 0.5)
    assert worst_metric({"faithfulness": None, "context_recall": 0.1}) == ("context_recall", 0.1)
    assert worst_metric(dict.fromkeys(METRIC_NAMES)) == (None, None)


DOC_A = make_doc_id("eval/a.md")
DOC_B = make_doc_id("eval/b.md")

TEXT_A = (
    "FastAPI raises RequestValidationError when a request contains invalid data. "
    "The handler can be overridden with app.exception_handler. "
    "Basic auth returns HTTP 401 Unauthorized when the header is missing."
)
TEXT_B = (
    "Static files are served from a directory with the StaticFiles class. "
    "Cross document synthesis needs evidence from more than one page."
)

ANCHOR_A1 = "RequestValidationError when a request contains invalid data"
ANCHOR_A2 = "Basic auth returns HTTP 401 Unauthorized when the header is missing."
ANCHOR_B1 = "Static files are served from a directory with the StaticFiles class"

CHUNK_A0 = make_chunk_id(Strategy.RECURSIVE, DOC_A, 0)
CHUNK_B0 = make_chunk_id(Strategy.RECURSIVE, DOC_B, 0)


def _chunk_for(doc_id: str, text: str, *, start: int = 0, end: int | None = None) -> Chunk:
    stop = len(text) if end is None else end
    body = text[start:stop]
    return Chunk(
        chunk_id=make_chunk_id(Strategy.RECURSIVE, doc_id, 0),
        doc_id=doc_id,
        strategy=Strategy.RECURSIVE,
        ordinal=0,
        text=body,
        char_start=start,
        char_end=stop,
        char_count=len(body),
        token_count=3,
        content_sha256=sha256_text(body),
    )


def _golden() -> GoldenDataset:
    questions = [
        GoldenQuestion(
            qid="q001",
            question="What raises RequestValidationError when a request contains invalid data?",
            query_type=QueryType.LOOKUP,
            reference_answer="FastAPI raises RequestValidationError.",
            is_answerable=True,
            evidence=(Evidence(doc_id=DOC_A, anchor_text=ANCHOR_A1),),
        ),
        GoldenQuestion(
            qid="q002",
            question="How is RequestValidationError related to files served by StaticFiles?",
            query_type=QueryType.SYNTHESIS,
            reference_answer=(
                "RequestValidationError is raised on invalid data. "
                "StaticFiles serves static files from a directory."
            ),
            is_answerable=True,
            evidence=(
                Evidence(doc_id=DOC_A, anchor_text=ANCHOR_A1),
                Evidence(doc_id=DOC_B, anchor_text=ANCHOR_B1),
            ),
        ),
        GoldenQuestion(
            qid="q003",
            question="Which HTTP status code does Basic auth return when the header is missing?",
            query_type=QueryType.EXACT_TERM,
            reference_answer="HTTP 401 Unauthorized.",
            is_answerable=True,
            evidence=(Evidence(doc_id=DOC_A, anchor_text=ANCHOR_A2),),
        ),
        GoldenQuestion(
            qid="q004",
            question="How do I configure Redis sessions?",
            query_type=QueryType.UNANSWERABLE,
            reference_answer="The documentation does not describe a Redis session store.",
            is_answerable=False,
        ),
        GoldenQuestion(
            qid="q005",
            question="What is the default request timeout?",
            query_type=QueryType.UNANSWERABLE,
            reference_answer="The documentation does not state a default timeout.",
            is_answerable=False,
        ),
    ]
    return build_golden(
        questions,
        documents={DOC_A: TEXT_A, DOC_B: TEXT_B},
        chunks=[_chunk_for(DOC_A, TEXT_A), _chunk_for(DOC_B, TEXT_B)],
    )


def _single_anchor_question(qid: str, anchor: str, *, doc_id: str = DOC_A) -> GoldenQuestion:
    return GoldenQuestion(
        qid=qid,
        question="A question about the anchor text?",
        query_type=QueryType.LOOKUP,
        reference_answer="The anchor text.",
        is_answerable=True,
        evidence=(Evidence(doc_id=doc_id, anchor_text=anchor),),
    )


def test_build_golden_exposes_documents_chunks_and_resolutions() -> None:
    golden = _golden()

    assert golden.documents[DOC_A] == TEXT_A
    assert golden.documents[DOC_B] == TEXT_B
    assert {chunk.chunk_id for chunk in golden.chunks} == {CHUNK_A0, CHUNK_B0}
    assert golden.chunks_by_doc[DOC_A][0].chunk_id == CHUNK_A0
    assert golden.qids == ("q001", "q002", "q003", "q004", "q005")

    assert golden.resolutions["q001"].expected_chunk_ids == (CHUNK_A0,)
    assert set(golden.resolutions["q002"].expected_chunk_ids) == {CHUNK_A0, CHUNK_B0}
    assert set(golden.resolutions["q002"].expected_doc_ids) == {DOC_A, DOC_B}
    assert golden.resolutions["q004"].expected_chunk_ids == ()
    assert golden.coverage_gaps == ()

    assert golden.question("q003").query_type is QueryType.EXACT_TERM
    assert golden.resolution("q001").expected_chunk_ids == (CHUNK_A0,)


def test_build_golden_raises_naming_the_qid_when_an_anchor_is_missing() -> None:
    question = _single_anchor_question("q007", "this anchor is definitely not in the document")
    with pytest.raises(GoldenAnchorError, match="q007"):
        build_golden(
            [question],
            documents={DOC_A: TEXT_A},
            chunks=[_chunk_for(DOC_A, TEXT_A)],
        )


def test_build_golden_raises_naming_the_qid_when_an_anchor_is_ambiguous() -> None:
    repeated = (
        "the same phrase appears twice here and then the same phrase appears twice here again"
    )
    anchor = "the same phrase appears twice here"
    question = _single_anchor_question("q008", anchor)
    with pytest.raises(GoldenAnchorError, match="q008"):
        build_golden(
            [question],
            documents={DOC_A: repeated},
            chunks=[_chunk_for(DOC_A, repeated)],
        )


def test_coverage_gap_is_reported_not_raised() -> None:
    question = _single_anchor_question("q009", ANCHOR_A1)
    start = TEXT_A.find(ANCHOR_A1) + 20
    golden = build_golden(
        [question],
        documents={DOC_A: TEXT_A},
        chunks=[_chunk_for(DOC_A, TEXT_A, start=start)],
    )
    assert golden.resolutions["q009"].expected_chunk_ids == ()
    assert golden.coverage_gaps == ("q009",)


def test_real_golden_file_loads_through_read_models() -> None:
    questions = load_golden_questions()

    assert len(questions) >= 30
    assert {question.query_type for question in questions} == set(QueryType)
    assert [question.qid for question in questions] == sorted(
        question.qid for question in questions
    )


@dataclass(frozen=True, slots=True)
class FakeStages:
    dense: tuple[ScoredChunk, ...] = ()
    sparse: tuple[ScoredChunk, ...] = ()
    fused: tuple[ScoredChunk, ...] = ()
    reranked: tuple[ScoredChunk, ...] = ()
    rerank_enabled: bool = True
    k_dense: int = 10
    k_sparse: int = 10
    k_fused: int = 10
    k_rerank: int = 3


def _result_payload(chunks: Sequence[ScoredChunk]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "rank": chunk.rank,
            "score": chunk.score,
            "text_sha256": sha256_text(chunk.text),
        }
        for chunk in chunks
    ]


@dataclass(frozen=True, slots=True)
class FakeDiagnosis:
    query: str
    query_id: str | None
    stages: FakeStages

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "query": self.query,
            "query_id": self.query_id,
            "stages": {
                "dense": {"k": self.stages.k_dense, "results": _result_payload(self.stages.dense)},
                "sparse": {
                    "k": self.stages.k_sparse,
                    "results": _result_payload(self.stages.sparse),
                },
                "fused": {
                    "k": self.stages.k_fused,
                    "k_rrf": 60,
                    "results": _result_payload(self.stages.fused),
                },
                "reranked": {
                    "k": self.stages.k_rerank,
                    "enabled": self.stages.rerank_enabled,
                    "results": _result_payload(self.stages.reranked),
                },
            },
            "evidence": {
                "is_answerable": True,
                "expected_chunk_ids": [],
                "expected_doc_ids": [],
                "stage_hit": {
                    "dense": False,
                    "sparse": False,
                    "fused": False,
                    "reranked": False,
                },
                "stage_rank": {
                    "dense": None,
                    "sparse": None,
                    "fused": None,
                    "reranked": None,
                },
                "first_failure_stage": None,
                "failure_reason": "no_evidence_defined",
            },
            "ablation": {"rerank_enabled": self.stages.rerank_enabled},
            "timings_ms": None,
        }


class FakePipeline:
    """Returns fixed stage lists keyed by ``query_id`` (falling back to the query text)."""

    def __init__(self, responses: Mapping[str, FakeStages]) -> None:
        self._responses = responses

    def run(self, query: str, query_id: str | None = None) -> FakeDiagnosis:
        stages = self._responses.get(query_id or query, FakeStages())
        return FakeDiagnosis(query=query, query_id=query_id, stages=stages)


def _as_scored(chunk: Chunk, *, rank: int = 1) -> ScoredChunk:
    return ScoredChunk.from_chunk(chunk, score=1.0, rank=rank, stage="reranked")


def _pipeline(*, rerank_enabled: bool = True) -> FakePipeline:
    golden = _golden()
    by_id = {chunk.chunk_id: chunk for chunk in golden.chunks}
    chunk_a = by_id[CHUNK_A0]
    chunk_b = by_id[CHUNK_B0]

    def stages(chunks: Sequence[Chunk]) -> FakeStages:
        scored = tuple(_as_scored(chunk, rank=index) for index, chunk in enumerate(chunks, start=1))
        return FakeStages(
            dense=scored,
            sparse=scored,
            fused=scored,
            reranked=scored,
            rerank_enabled=rerank_enabled,
        )

    return FakePipeline(
        {
            "q001": stages([chunk_a]),
            "q002": stages([chunk_a, chunk_b]),
            "q003": stages([chunk_b]),
            "q004": FakeStages(rerank_enabled=rerank_enabled),
            "q005": FakeStages(rerank_enabled=rerank_enabled),
        }
    )


def _judge() -> FakeJudge:
    return FakeJudge(support=1.0, relevance=1.0, usefulness=1.0)


def _end_to_end(*, settings: Settings = SETTINGS, label: str = "baseline") -> EvalRun:
    return run_evaluation(
        _golden(),
        _pipeline(),
        settings,
        label=label,
        generated_at=GENERATED_AT,
        judge=_judge(),
    )


TOP_LEVEL_KEYS = {
    "schema_version",
    "run_id",
    "label",
    "config",
    "overall",
    "by_query_type",
    "per_query",
    "failures",
    "generated_at",
}
PER_QUERY_KEYS = {
    "qid",
    "query_type",
    "question",
    "answer",
    "reference_answer",
    "abstained",
    "metrics",
    "retrieved_chunk_ids",
    "retrieved_doc_ids",
    "diagnose",
    "latency_ms",
    "token_usage",
    "cost_usd",
}
DIAGNOSE_KEYS = {
    "schema_version",
    "query",
    "query_id",
    "stages",
    "evidence",
    "ablation",
    "timings_ms",
}
EVIDENCE_KEYS = {
    "is_answerable",
    "expected_chunk_ids",
    "expected_doc_ids",
    "stage_hit",
    "stage_rank",
    "first_failure_stage",
    "failure_reason",
}
FAILURE_KEYS = {
    "cluster",
    "qid",
    "query_type",
    "worst_metric",
    "worst_value",
    "stage_diagnosis",
    "pattern",
    "trace",
}


def test_eval_run_serialises_to_exactly_the_schema_six_key_set() -> None:
    payload = _end_to_end().to_dict()

    assert set(payload) == TOP_LEVEL_KEYS
    assert payload["schema_version"] == "1.0"
    assert payload["label"] == "baseline"
    assert re.fullmatch(r"pipeline\.\d+\.[0-9a-f]{10}", payload["run_id"]) is not None
    assert payload["generated_at"] == GENERATED_AT
    assert set(payload["config"]) >= {
        "seed",
        "chunking_strategy",
        "embedding_provider",
        "rerank_enabled",
        "judge_provider",
    }

    assert set(payload["overall"]) == set(METRIC_NAMES) | {"n_questions", "abstention_accuracy"}
    assert payload["overall"]["n_questions"] == 5

    assert set(payload["by_query_type"]) == {
        "lookup",
        "synthesis",
        "exact_term",
        "unanswerable",
    }
    for query_type in ("lookup", "synthesis", "exact_term"):
        assert set(payload["by_query_type"][query_type]) == set(METRIC_NAMES) | {"n_questions"}
    assert set(payload["by_query_type"]["unanswerable"]) == set(METRIC_NAMES) | {
        "n_questions",
        "abstention_accuracy",
    }
    assert {key: value["n_questions"] for key, value in payload["by_query_type"].items()} == {
        "lookup": 1,
        "synthesis": 1,
        "exact_term": 1,
        "unanswerable": 2,
    }

    assert [entry["qid"] for entry in payload["per_query"]] == [
        "q001",
        "q002",
        "q003",
        "q004",
        "q005",
    ]
    for entry in payload["per_query"]:
        assert set(entry) == PER_QUERY_KEYS
        assert set(entry["metrics"]) == set(METRIC_NAMES)
        assert set(entry["latency_ms"]) == {"embed", "retrieve", "rerank", "generate", "total"}
        assert set(entry["token_usage"]) == {
            "input_tokens",
            "output_tokens",
            "embedding_tokens",
            "rerank_pairs",
        }
        assert set(entry["cost_usd"]) == {"embedding", "input", "output", "rerank", "total"}
        assert set(entry["diagnose"]) == DIAGNOSE_KEYS
        assert set(entry["diagnose"]["evidence"]) == EVIDENCE_KEYS
        assert entry["diagnose"]["timings_ms"] is None


def test_diagnose_block_is_attributed_to_the_resolved_evidence() -> None:
    payload = _end_to_end().to_dict()
    by_qid = {entry["qid"]: entry for entry in payload["per_query"]}

    assert by_qid["q001"]["diagnose"]["evidence"]["expected_chunk_ids"] == [CHUNK_A0]
    assert by_qid["q001"]["diagnose"]["evidence"]["failure_reason"] == "success"
    assert all(by_qid["q001"]["diagnose"]["evidence"]["stage_hit"].values())

    assert by_qid["q003"]["diagnose"]["evidence"]["expected_chunk_ids"] == [CHUNK_A0]
    assert by_qid["q003"]["retrieved_chunk_ids"] == [CHUNK_B0]
    assert by_qid["q003"]["diagnose"]["evidence"]["failure_reason"] == "retrieval_miss"
    assert by_qid["q003"]["diagnose"]["evidence"]["first_failure_stage"] == "dense+sparse"

    assert by_qid["q004"]["diagnose"]["evidence"]["expected_chunk_ids"] == []
    assert by_qid["q004"]["diagnose"]["evidence"]["failure_reason"] == "not_applicable"


def test_run_id_is_the_documented_composition() -> None:
    payload = _end_to_end().to_dict()
    assert payload["run_id"].startswith("pipeline.42.")

    assert payload["run_id"] == _end_to_end().to_dict()["run_id"]


def _single_question_golden() -> GoldenDataset:
    question = GoldenQuestion(
        qid="q001",
        question="What raises RequestValidationError when a request contains invalid data?",
        query_type=QueryType.LOOKUP,
        reference_answer="FastAPI raises RequestValidationError.",
        is_answerable=True,
        evidence=(Evidence(doc_id=DOC_A, anchor_text=ANCHOR_A1),),
    )
    return build_golden([question], documents={DOC_A: TEXT_A}, chunks=[_chunk_for(DOC_A, TEXT_A)])


def test_evidence_hit_honours_the_stage_k_boundary() -> None:
    golden = _single_question_golden()
    chunk = golden.chunks[0]
    pipeline = FakePipeline(
        {
            "q001": FakeStages(
                dense=(_as_scored(chunk, rank=1),),
                sparse=(),
                fused=(_as_scored(chunk, rank=1),),
                reranked=(_as_scored(chunk, rank=4),),
                k_rerank=3,
            )
        }
    )

    payload = run_evaluation(
        golden, pipeline, SETTINGS, generated_at=GENERATED_AT, judge=_judge()
    ).to_dict()

    evidence = payload["per_query"][0]["diagnose"]["evidence"]
    assert evidence["stage_hit"] == {
        "dense": True,
        "sparse": False,
        "fused": True,
        "reranked": False,
    }
    assert evidence["stage_rank"]["reranked"] is None
    assert evidence["failure_reason"] == "reranker_filtered"


def test_cost_buckets_sum_to_total_exactly() -> None:
    payload = run_evaluation(
        _golden(),
        _pipeline(),
        PRICED_SETTINGS,
        generated_at=GENERATED_AT,
        judge=_judge(),
    ).to_dict()

    for entry in payload["per_query"]:
        cost = entry["cost_usd"]
        components = cost["embedding"] + cost["input"] + cost["output"] + cost["rerank"]
        assert cost["total"] == pytest.approx(components, abs=1e-12)
        assert cost["total"] == round(components, 8)
        assert cost["total"] >= 0.0

    assert any(entry["cost_usd"]["total"] > 0.0 for entry in payload["per_query"])
    assert any(entry["cost_usd"]["rerank"] > 0.0 for entry in payload["per_query"])


def test_token_usage_records_the_rerank_pair_count_and_disables_it_when_rerank_is_off() -> None:
    enabled = _end_to_end().to_dict()
    by_qid = {entry["qid"]: entry for entry in enabled["per_query"]}
    assert by_qid["q001"]["token_usage"]["rerank_pairs"] == 1
    assert by_qid["q001"]["token_usage"]["embedding_tokens"] > 0
    assert by_qid["q001"]["token_usage"]["input_tokens"] > 0

    disabled = run_evaluation(
        _golden(),
        _pipeline(rerank_enabled=False),
        SETTINGS,
        generated_at=GENERATED_AT,
        judge=_judge(),
    ).to_dict()
    disabled_by_qid = {entry["qid"]: entry for entry in disabled["per_query"]}
    assert disabled_by_qid["q001"]["token_usage"]["rerank_pairs"] == 0


def test_abstention_accuracy_is_the_fraction_of_unanswerable_abstentions() -> None:
    payload = _end_to_end().to_dict()
    unanswerable = [
        entry for entry in payload["per_query"] if entry["query_type"] == "unanswerable"
    ]
    expected = sum(1 for entry in unanswerable if entry["abstained"]) / len(unanswerable)

    assert payload["overall"]["abstention_accuracy"] == pytest.approx(expected)
    assert payload["by_query_type"]["unanswerable"]["abstention_accuracy"] == pytest.approx(
        expected
    )


def test_run_evaluation_default_judge_is_offline_and_in_range() -> None:
    run = run_evaluation(_golden(), _pipeline(), SETTINGS, generated_at=GENERATED_AT)
    for metric in METRIC_NAMES:
        value = run.overall.value(metric)
        if value is not None:
            assert math.isfinite(value)
            assert 0.0 <= value <= 1.0


def test_run_evaluation_is_deterministic_apart_from_measured_latency() -> None:
    first = _end_to_end().to_dict()
    second = _end_to_end().to_dict()
    for payload in (first, second):
        for entry in payload["per_query"]:
            entry.pop("latency_ms")
    assert first == second


def _metrics(**overrides: float | None) -> dict[str, float | None]:
    values: dict[str, float | None] = {}
    for metric in METRIC_NAMES:
        values[metric] = 1.0
    values.update(overrides)
    return values


def _null_metrics() -> dict[str, float | None]:
    return dict.fromkeys(METRIC_NAMES, None)


def _diagnose_payload(
    *,
    query_type: QueryType,
    failure_reason: str,
    expected: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "query": "placeholder question?",
        "query_id": None,
        "stages": {
            "dense": {"k": 10, "results": []},
            "sparse": {"k": 10, "results": []},
            "fused": {"k": 10, "k_rrf": 60, "results": []},
            "reranked": {"k": 3, "enabled": True, "results": []},
        },
        "evidence": {
            "is_answerable": query_type is not QueryType.UNANSWERABLE,
            "expected_chunk_ids": list(expected),
            "expected_doc_ids": [],
            "stage_hit": {"dense": False, "sparse": False, "fused": False, "reranked": False},
            "stage_rank": {"dense": None, "sparse": None, "fused": None, "reranked": None},
            "first_failure_stage": None,
            "failure_reason": failure_reason,
        },
        "ablation": {"rerank_enabled": True},
        "timings_ms": None,
    }


def _query_result(
    qid: str,
    *,
    query_type: QueryType = QueryType.LOOKUP,
    abstained: bool = False,
    metrics: Mapping[str, float | None] | None = None,
    failure_reason: str = "success",
    expected: Sequence[str] = (),
    retrieved: Sequence[str] | None = None,
) -> QueryResult:
    retrieved_ids = tuple(expected) if retrieved is None else tuple(retrieved)
    return QueryResult(
        qid=qid,
        query_type=query_type,
        question=f"Question {qid}?",
        answer="An answer.",
        reference_answer="A reference answer.",
        abstained=abstained,
        metrics=_metrics() if metrics is None else dict(metrics),
        retrieved_chunk_ids=retrieved_ids,
        retrieved_doc_ids=(),
        diagnose=_diagnose_payload(
            query_type=query_type, failure_reason=failure_reason, expected=expected
        ),
        latency_ms=LatencyMs(embed=None, retrieve=1.0, rerank=0.0, generate=0.5, total=1.5),
        token_usage=TokenCounts(
            input_tokens=10, output_tokens=5, embedding_tokens=3, rerank_pairs=0
        ),
        cost_usd=CostUsd(embedding=0.0, input=0.0, output=0.0, rerank=0.0, total=0.0),
    )


def _make_run(queries: Sequence[QueryResult], *, label: str = "baseline") -> EvalRun:
    run = EvalRun(
        run_id="pipeline.42.0123456789",
        label=label,
        config={
            "seed": 42,
            "chunking_strategy": "recursive",
            "embedding_provider": "hashing",
            "rerank_enabled": True,
        },
        overall=summarise(list(queries)),
        per_query=tuple(queries),
        generated_at=GENERATED_AT,
    )

    return replace(run, failures=tuple(pull_failures(run)))


def test_segment_means_are_hand_computable_and_include_empty_types() -> None:
    run = _make_run(
        [
            _query_result(
                "q001",
                metrics=_metrics(
                    faithfulness=0.5,
                    answer_relevancy=0.5,
                    context_precision=0.5,
                    context_recall=0.5,
                ),
            ),
            _query_result(
                "q002",
                metrics=_metrics(
                    faithfulness=1.0,
                    answer_relevancy=None,
                    context_precision=0.0,
                    context_recall=None,
                ),
            ),
            _query_result(
                "q003",
                query_type=QueryType.UNANSWERABLE,
                abstained=True,
                metrics=_null_metrics(),
            ),
        ]
    )

    summary = segment(run)

    assert set(summary) == set(QueryType)
    lookup = summary[QueryType.LOOKUP]
    assert lookup.n_questions == 2
    assert lookup.value("faithfulness") == pytest.approx(0.75)
    assert lookup.value("answer_relevancy") == pytest.approx(0.5)
    assert lookup.value("context_precision") == pytest.approx(0.25)
    assert lookup.value("context_recall") == pytest.approx(0.5)

    for empty_type in (QueryType.SYNTHESIS, QueryType.EXACT_TERM):
        empty = summary[empty_type]
        assert empty.n_questions == 0
        assert all(empty.value(metric) is None for metric in METRIC_NAMES)
        assert empty.abstention_accuracy is None

    unanswerable = summary[QueryType.UNANSWERABLE]
    assert unanswerable.n_questions == 1
    assert unanswerable.abstention_accuracy == 1.0


def test_segment_abstention_accuracy_counts_only_unanswerable_questions() -> None:
    run = _make_run(
        [
            _query_result(
                "q001", query_type=QueryType.UNANSWERABLE, abstained=True, metrics=_null_metrics()
            ),
            _query_result(
                "q002",
                query_type=QueryType.UNANSWERABLE,
                abstained=False,
                metrics=_metrics(faithfulness=1.0, answer_relevancy=None),
            ),
            _query_result("q003", abstained=True, metrics=_metrics(answer_relevancy=0.0)),
        ]
    )
    payload = run.to_dict()

    assert payload["overall"]["abstention_accuracy"] == pytest.approx(0.5)
    assert payload["by_query_type"]["unanswerable"]["abstention_accuracy"] == pytest.approx(0.5)
    assert "abstention_accuracy" not in payload["by_query_type"]["lookup"]


def test_abstention_accuracy_is_null_when_there_are_no_unanswerable_questions() -> None:
    payload = _make_run([_query_result("q001")]).to_dict()

    assert "abstention_accuracy" in payload["overall"]
    assert payload["overall"]["abstention_accuracy"] is None
    assert payload["by_query_type"]["unanswerable"]["n_questions"] == 0
    assert payload["by_query_type"]["unanswerable"]["abstention_accuracy"] is None


def test_empty_segment_serialises_zero_questions_and_null_metrics() -> None:
    payload = _make_run([_query_result("q001")]).to_dict()
    for query_type in ("synthesis", "exact_term", "unanswerable"):
        segment_payload = payload["by_query_type"][query_type]
        assert segment_payload["n_questions"] == 0
        assert all(segment_payload[metric] is None for metric in METRIC_NAMES)


_C1 = "recursive/doc_000000000001/0000"
_C2 = "recursive/doc_000000000002/0000"
_C3 = "recursive/doc_000000000003/0000"


def _clustered_run() -> EvalRun:
    failing_recall = _metrics(context_recall=0.2)
    failing_faithfulness = _metrics(faithfulness=0.3)
    queries = [
        _query_result("q001", abstained=True, metrics=_metrics(answer_relevancy=0.0)),
        _query_result("q002", abstained=True, metrics=_metrics(answer_relevancy=0.0)),
        _query_result(
            "q003",
            query_type=QueryType.UNANSWERABLE,
            abstained=False,
            metrics=_metrics(answer_relevancy=None, context_precision=None, context_recall=None),
        ),
        _query_result(
            "q004",
            query_type=QueryType.UNANSWERABLE,
            abstained=False,
            metrics=_metrics(answer_relevancy=None, context_precision=None, context_recall=None),
        ),
        _query_result(
            "q005",
            failure_reason="reranker_filtered",
            expected=(_C1,),
            retrieved=(_C3,),
            metrics=_metrics(context_recall=0.1),
        ),
        _query_result(
            "q006",
            failure_reason="reranker_filtered",
            expected=(_C1,),
            retrieved=(_C3,),
            metrics=_metrics(context_recall=0.1),
        ),
        _query_result(
            "q007",
            failure_reason="retrieval_miss",
            expected=(_C1,),
            retrieved=(),
            metrics=_metrics(context_recall=0.0, context_precision=0.0),
        ),
        _query_result(
            "q008",
            failure_reason="dense_miss",
            expected=(_C1,),
            retrieved=(),
            metrics=_metrics(context_recall=0.0, context_precision=0.0),
        ),
        _query_result(
            "q009",
            query_type=QueryType.SYNTHESIS,
            expected=(_C1, _C2),
            retrieved=(_C1, _C2),
            metrics=failing_recall,
        ),
        _query_result(
            "q010",
            query_type=QueryType.SYNTHESIS,
            expected=(_C1, _C2),
            retrieved=(_C1, _C2),
            metrics=failing_recall,
        ),
        _query_result(
            "q011",
            query_type=QueryType.EXACT_TERM,
            expected=(_C1,),
            retrieved=(_C1,),
            metrics=failing_faithfulness,
        ),
        _query_result(
            "q012",
            query_type=QueryType.EXACT_TERM,
            expected=(_C1,),
            retrieved=(_C1,),
            metrics=failing_faithfulness,
        ),
        _query_result(
            "q013",
            expected=(_C1, _C2),
            retrieved=(_C1,),
            metrics=failing_recall,
        ),
        _query_result(
            "q014",
            expected=(_C1, _C2),
            retrieved=(_C1,),
            metrics=failing_recall,
        ),
    ]
    return _make_run(queries)


def test_pull_failures_emits_at_least_two_cases_per_cluster_with_named_patterns() -> None:
    cases = pull_failures(_clustered_run())

    assert {case.cluster for case in cases} == set(FAILURE_CLUSTERS)
    for cluster in FAILURE_CLUSTERS:
        members = [case for case in cases if case.cluster == cluster]
        assert len(members) >= MIN_CASES_PER_CLUSTER
        assert len(members) <= 3
        assert {case.pattern for case in members} == {FAILURE_PATTERNS[cluster]}
        for case in members:
            assert case.stage_diagnosis
            assert case.trace["diagnose"]["evidence"]["failure_reason"] == case.stage_diagnosis
            assert "retrieved_chunk_ids" in case.trace
            assert "answer" in case.trace
            assert "abstained" in case.trace

    assert [(case.cluster, case.qid) for case in cases] == sorted(
        (case.cluster, case.qid) for case in cases
    )


def test_pull_failures_respects_top_n_and_rejects_a_single_case_request() -> None:
    cases = pull_failures(_clustered_run(), top_n=2)
    for cluster in FAILURE_CLUSTERS:
        members = [case for case in cases if case.cluster == cluster]
        assert len(members) == 2

    with pytest.raises(ValueError, match="top_n"):
        pull_failures(_clustered_run(), top_n=1)


def test_a_lone_case_is_not_promoted_to_a_cluster() -> None:
    run = _make_run(
        [
            _query_result("q001", abstained=True, metrics=_metrics(answer_relevancy=0.0)),
            _query_result(
                "q002",
                failure_reason="retrieval_miss",
                expected=(_C1,),
                retrieved=(),
                metrics=_metrics(context_recall=0.0),
            ),
            _query_result(
                "q003",
                failure_reason="retrieval_miss",
                expected=(_C1,),
                retrieved=(),
                metrics=_metrics(context_recall=0.0),
            ),
        ]
    )
    cases = pull_failures(run)

    assert {case.cluster for case in cases} == {"retrieval_miss"}
    assert len(cases) == 2


def test_classify_cluster_returns_none_for_a_recovered_miss_and_for_healthy_queries() -> None:
    recovered = _query_result(
        "q001",
        failure_reason="retrieval_miss",
        expected=(_C1,),
        retrieved=(),
        metrics=_metrics(),
    )
    assert classify_cluster(recovered) is None
    assert classify_cluster(_query_result("q002")) is None


def test_failure_case_serialisation_matches_the_schema_six_shape() -> None:
    payload = _clustered_run().to_dict()

    assert payload["failures"]
    for entry in payload["failures"]:
        assert set(entry) == FAILURE_KEYS
        assert entry["cluster"] in FAILURE_CLUSTERS
        assert entry["pattern"] == FAILURE_PATTERNS[entry["cluster"]]
        assert entry["worst_metric"] in set(METRIC_NAMES)
    assert [(entry["cluster"], entry["qid"]) for entry in payload["failures"]] == sorted(
        (entry["cluster"], entry["qid"]) for entry in payload["failures"]
    )


def test_write_reports_creates_both_files_with_the_per_type_table(tmp_path: Path) -> None:
    run = _clustered_run()
    out_dir = tmp_path / "reports"
    write_reports(run, out_dir)

    metrics_path = out_dir / "baseline_metrics.json"
    report_path = out_dir / EVAL_REPORT_FILENAME
    assert metrics_path.is_file()
    assert report_path.is_file()

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["label"] == "baseline"

    markdown = report_path.read_text(encoding="utf-8")
    assert "## Overall" in markdown
    assert "## By query type" in markdown
    assert "## Worst queries" in markdown
    assert "## Failure clusters" in markdown
    for query_type in ("lookup", "synthesis", "exact_term", "unanswerable"):
        assert f"| {query_type} |" in markdown
    for cluster in FAILURE_CLUSTERS:
        assert cluster in markdown
    for pattern in FAILURE_PATTERNS.values():
        assert pattern in markdown


def test_write_reports_is_byte_identical_across_directories(tmp_path: Path) -> None:
    run = _end_to_end()
    first = tmp_path / "first"
    second = tmp_path / "second"

    write_reports(run, first)
    write_reports(run, second)

    assert (first / "baseline_metrics.json").read_bytes() == (
        second / "baseline_metrics.json"
    ).read_bytes()
    assert (first / EVAL_REPORT_FILENAME).read_bytes() == (
        second / EVAL_REPORT_FILENAME
    ).read_bytes()


def test_label_selects_the_metrics_filename(tmp_path: Path) -> None:
    run = _end_to_end(label="iteration2")
    write_reports(run, tmp_path)

    assert (tmp_path / "iteration2_metrics.json").is_file()
    assert not (tmp_path / "baseline_metrics.json").exists()


def test_metrics_filename_validates_the_label() -> None:
    assert metrics_filename("baseline") == "baseline_metrics.json"
    assert metrics_filename("iteration2") == "iteration2_metrics.json"
    for unsafe in ("", "../evil", "a/b", ".hidden"):
        with pytest.raises(ValueError, match="label"):
            metrics_filename(unsafe)


def test_render_report_is_pure() -> None:
    run = _clustered_run()
    assert render_report(run) == render_report(run)


def test_report_does_not_call_the_clock_or_write_outside_out_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "only"
    write_reports(_make_run([_query_result("q001")]), out_dir)
    assert sorted(path.name for path in out_dir.iterdir()) == sorted(
        ["baseline_metrics.json", EVAL_REPORT_FILENAME]
    )
