"""Tests for ``src/retrieval`` — hybrids, fusion, reranking, diagnosis."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from common.config import Settings
from common.io import canonical_hash, read_json
from common.text import normalize_text
from common.types import Chunk, ScoredChunk, make_chunk_id, make_doc_id, sha256_text
from llm.embeddings import get_embedder
from retrieval.dense import DenseRetriever
from retrieval.diagnose import StageResults, diagnose
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.pipeline import RetrievalPipeline
from retrieval.rerank import (
    DEFAULT_LEXICAL_MODEL,
    BGEReranker,
    LexicalCrossEncoderReranker,
    get_reranker,
)
from retrieval.sparse import BM25Retriever

DOC_A = make_doc_id("docs/en/tutorial/body.md")
DOC_B = make_doc_id("docs/en/tutorial/query-params.md")
DOC_C = make_doc_id("docs/en/tutorial/security.md")
DOC_D = make_doc_id("docs/en/tutorial/testing.md")

CHUNK_A0 = make_chunk_id("recursive", DOC_A, 0)
CHUNK_A1 = make_chunk_id("recursive", DOC_A, 1)
CHUNK_A2 = make_chunk_id("recursive", DOC_A, 2)
CHUNK_B0 = make_chunk_id("recursive", DOC_B, 0)
CHUNK_B1 = make_chunk_id("recursive", DOC_B, 1)
CHUNK_B2 = make_chunk_id("recursive", DOC_B, 2)
CHUNK_C0 = make_chunk_id("recursive", DOC_C, 0)
CHUNK_C1 = make_chunk_id("recursive", DOC_C, 1)
CHUNK_C2 = make_chunk_id("recursive", DOC_C, 2)
CHUNK_D0 = make_chunk_id("recursive", DOC_D, 0)
CHUNK_D1 = make_chunk_id("recursive", DOC_D, 1)
CHUNK_D2 = make_chunk_id("recursive", DOC_D, 2)
CHUNK_D3 = make_chunk_id("recursive", DOC_D, 3)


_BODY_PARAGRAPH = (
    "The request body is sent by the client to the server as JSON. FastAPI reads the body, "
    "validates the declared fields and converts the payload into the declared Pydantic model. "
    "When a path parameter cannot be parsed as an int, RequestValidationError is raised by "
    "FastAPI before the endpoint function runs. The response includes the location, the type "
    "and the message for every invalid field so the client can correct the payload. Nested "
    "models and lists of models are validated recursively, and defaults are applied after "
    "validation succeeds. The endpoint receives an instance of the declared model, never a "
    "raw dictionary, which keeps the handler type-safe and easy to document."
)
_VALIDATION_DISTRACTOR = (
    "Validation errors: request validation errors are returned when the request body, path "
    "parameters or query parameters fail validation. Each validation error describes the "
    "request validation error location and the request validation error message."
)

_SPECS: tuple[tuple[str, int, str], ...] = (
    (DOC_A, 0, _BODY_PARAGRAPH),
    (DOC_A, 1, _VALIDATION_DISTRACTOR),
    (
        DOC_A,
        2,
        "The request body is declared with a Pydantic BaseModel. Validation of the request "
        "body happens before the endpoint function runs.",
    ),
    (
        DOC_B,
        0,
        "Query parameters are declared as function arguments. Declare a query parameter as "
        "optional by giving it a default value of None.",
    ),
    (
        DOC_B,
        1,
        "Required query parameters have no default value. Optional query parameters have a "
        "default value.",
    ),
    (
        DOC_B,
        2,
        "Declaring query parameters optional: use Optional[str] = None or a default value.",
    ),
    (
        DOC_C,
        0,
        "APIKeyHeader security scheme reads an API key from a header. The dependency "
        "Depends(api_key_header) validates the key.",
    ),
    (
        DOC_C,
        1,
        "OAuth2 password bearer flow: the token endpoint returns an access token for a valid "
        "username and password.",
    ),
    (
        DOC_C,
        2,
        "Security dependencies are declared with Depends and raise HTTPException 401 when "
        "credentials are missing.",
    ),
    (
        DOC_D,
        0,
        "TestClient from fastapi.testclient sends requests to the application without a "
        "network server.",
    ),
    (DOC_D, 1, "Async tests use pytest.mark.anyio. The TestClient is synchronous."),
    (DOC_D, 2, "Override dependencies in tests with app.dependency_overrides."),
    (
        DOC_D,
        3,
        "With TestClient, use with TestClient(app) as client to run startup and shutdown events.",
    ),
)


def _make_chunk(doc_id: str, ordinal: int, text: str, char_start: int = 0) -> Chunk:
    normalised = normalize_text(text)
    return Chunk(
        chunk_id=make_chunk_id("recursive", doc_id, ordinal),
        doc_id=doc_id,
        strategy="recursive",
        ordinal=ordinal,
        text=normalised,
        char_start=char_start,
        char_end=char_start + len(normalised),
        char_count=len(normalised),
        token_count=max(1, len(normalised.split())),
        content_sha256=sha256_text(normalised),
    )


def _build_corpus() -> tuple[Chunk, ...]:
    chunks: list[Chunk] = []
    offsets: dict[str, int] = {}
    for doc_id, ordinal, text in _SPECS:
        start = offsets.get(doc_id, 0)
        chunk = _make_chunk(doc_id, ordinal, text, start)
        offsets[doc_id] = start + len(chunk.text) + 2
        chunks.append(chunk)
    return tuple(chunks)


@pytest.fixture()
def chunks() -> tuple[Chunk, ...]:
    return _build_corpus()


@pytest.fixture()
def by_id(chunks: tuple[Chunk, ...]) -> dict[str, Chunk]:
    return {chunk.chunk_id: chunk for chunk in chunks}


@pytest.fixture()
def make_settings(tmp_path: Path) -> Any:
    """Settings resolved from defaults + explicit env only (no repo settings.yaml)."""

    def _make(**env: str) -> Settings:
        return Settings.load(env=env, settings_file=tmp_path / "absent-settings.yaml")

    return _make


def _hashing_embedder() -> Any:
    return get_embedder("hashing", "hashing-256", 256)


def _scored(
    chunk: Chunk,
    *,
    rank: int,
    stage: str,
    score: float | None = None,
    metadata: dict[str, str] | None = None,
) -> ScoredChunk:
    return ScoredChunk.from_chunk(
        chunk,
        score=(1.0 / rank if score is None else score),
        rank=rank,
        stage=stage,  # type: ignore[arg-type]
        metadata=metadata or {},
    )


class _StubPipeline:
    """Structural stand-in for ``RetrievalPipeline``: fixed stage results, no index."""

    def __init__(
        self,
        settings: Settings,
        *,
        dense: Sequence[str],
        sparse: Sequence[str],
        fused: Sequence[str],
        reranked: Sequence[str],
        by_id: dict[str, Chunk],
        rerank_enabled: bool = True,
    ) -> None:
        self._settings = settings
        self._stages = StageResults(
            dense=tuple(
                _scored(by_id[chunk_id], rank=rank, stage="dense")
                for rank, chunk_id in enumerate(dense, start=1)
            ),
            sparse=tuple(
                _scored(by_id[chunk_id], rank=rank, stage="sparse")
                for rank, chunk_id in enumerate(sparse, start=1)
            ),
            fused=tuple(
                _scored(by_id[chunk_id], rank=rank, stage="fused")
                for rank, chunk_id in enumerate(fused, start=1)
            ),
            reranked=tuple(
                _scored(by_id[chunk_id], rank=rank, stage="reranked")
                for rank, chunk_id in enumerate(reranked, start=1)
            ),
            rerank_enabled=rerank_enabled,
        )

    @property
    def settings(self) -> Settings:
        return self._settings

    def search_stages(self, query: str, *, rerank_enabled: bool | None = None) -> StageResults:
        return self._stages


def test_dense_orders_by_cosine_and_reassigns_ranks(chunks: tuple[Chunk, ...]) -> None:
    dense = DenseRetriever.build(chunks, _hashing_embedder(), persist=False)
    results = dense.search("How do I declare a query parameter as optional?", 5)

    assert [result.rank for result in results] == [1, 2, 3, 4, 5]
    assert all(result.stage == "dense" for result in results)

    assert {result.chunk_id for result in results[:2]} <= {CHUNK_B0, CHUNK_B2}
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0].metadata["retriever"] == "dense"


def test_dense_search_requires_positive_k(chunks: tuple[Chunk, ...]) -> None:
    dense = DenseRetriever.build(chunks, _hashing_embedder(), persist=False)
    with pytest.raises(ValueError, match="k must be >= 1"):
        dense.search("anything", 0)


def test_dense_index_persists_and_rebuilds_only_on_content_change(
    chunks: tuple[Chunk, ...], tmp_path: Path
) -> None:
    embedder = _hashing_embedder()
    index_dir = tmp_path / "index"

    first = DenseRetriever.build(chunks, embedder, index_dir=index_dir)
    assert first.loaded_from_cache is False
    assert {path.name for path in index_dir.iterdir()} == {
        "dense_manifest.json",
        "dense_matrix.npy",
        "dense_chunks.jsonl",
    }
    manifest = read_json(index_dir / "dense_manifest.json")
    assert manifest["content_hash"] == first.content_hash
    assert manifest["n_chunks"] == len(chunks)

    second = DenseRetriever.build(tuple(reversed(chunks)), embedder, index_dir=index_dir)
    assert second.loaded_from_cache is True
    assert [r.chunk_id for r in second.search("optional", 3)] == [
        r.chunk_id for r in first.search("optional", 3)
    ]

    changed = tuple(
        _make_chunk(DOC_A, 0, chunk.text + " Extra clause about JSON Schema.", chunk.char_start)
        if chunk.chunk_id == CHUNK_A0
        else chunk
        for chunk in chunks
    )
    third = DenseRetriever.build(changed, embedder, index_dir=index_dir)
    assert third.loaded_from_cache is False
    assert third.content_hash != first.content_hash

    (index_dir / "dense_matrix.npy").unlink()
    fourth = DenseRetriever.build(changed, embedder, index_dir=index_dir)
    assert fourth.loaded_from_cache is False


def test_dense_embedder_identity_is_part_of_the_cache_key(
    chunks: tuple[Chunk, ...], tmp_path: Path
) -> None:
    index_dir = tmp_path / "index"
    small = get_embedder("hashing", "hashing-128", 128)
    first = DenseRetriever.build(chunks, small, index_dir=index_dir)
    assert first.dim == 128

    large = DenseRetriever.build(chunks, _hashing_embedder(), index_dir=index_dir)
    assert large.loaded_from_cache is False
    assert large.dim == 256


def test_empty_dense_and_sparse_indexes_return_no_results() -> None:
    assert DenseRetriever.build((), _hashing_embedder(), persist=False).search("x", 3) == []
    assert BM25Retriever.build(()).search("x", 3) == []


def test_bm25_exact_identifier_beats_dense(chunks: tuple[Chunk, ...]) -> None:
    """The module's core argument: an exact API name is decisive for BM25."""
    query = "RequestValidationError"
    sparse = BM25Retriever.build(chunks)
    dense = DenseRetriever.build(chunks, _hashing_embedder(), persist=False)

    sparse_results = sparse.search(query, 3)
    dense_results = dense.search(query, 3)

    assert sparse_results[0].chunk_id == CHUNK_A0
    assert sparse_results[0].score > 0.0
    assert all(result.stage == "sparse" for result in sparse_results)
    assert CHUNK_A0 not in [result.chunk_id for result in dense_results]


def test_bm25_ranks_are_dense_and_scores_descending(chunks: tuple[Chunk, ...]) -> None:
    sparse = BM25Retriever.build(chunks)
    results = sparse.search("check query parameters optional default", 4)
    assert [result.rank for result in results] == [1, 2, 3, 4]
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)
    with pytest.raises(ValueError, match="k must be >= 1"):
        sparse.search("q", 0)


def test_rrf_arithmetic_matches_hand_computed_example(by_id: dict[str, Chunk]) -> None:
    dense = [
        _scored(by_id[CHUNK_A0], rank=1, stage="dense"),
        _scored(by_id[CHUNK_B0], rank=2, stage="dense"),
        _scored(by_id[CHUNK_C0], rank=3, stage="dense"),
    ]
    sparse = [
        _scored(by_id[CHUNK_B0], rank=1, stage="sparse"),
        _scored(by_id[CHUNK_D0], rank=2, stage="sparse"),
        _scored(by_id[CHUNK_A0], rank=3, stage="sparse"),
    ]

    fused = reciprocal_rank_fusion([dense, sparse], k=60)

    assert [result.chunk_id for result in fused] == [CHUNK_B0, CHUNK_A0, CHUNK_D0, CHUNK_C0]
    assert [result.rank for result in fused] == [1, 2, 3, 4]
    assert all(result.stage == "fused" for result in fused)
    assert fused[0].score == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused[1].score == pytest.approx(1.0 / 61 + 1.0 / 63)
    assert fused[2].score == pytest.approx(1.0 / 62)
    assert fused[3].score == pytest.approx(1.0 / 63)
    assert fused[0].metadata["sources"] == "dense,sparse"
    assert fused[2].metadata["sources"] == "sparse"


def test_rrf_dedupes_and_breaks_ties_by_chunk_id(by_id: dict[str, Chunk]) -> None:
    lower = by_id[CHUNK_B0]
    higher = by_id[CHUNK_A0]
    fused = reciprocal_rank_fusion(
        [
            [_scored(higher, rank=1, stage="dense")],
            [_scored(lower, rank=1, stage="sparse")],
        ],
        k=60,
    )
    assert [result.chunk_id for result in fused] == [CHUNK_B0, CHUNK_A0]
    assert fused[0].score == pytest.approx(fused[1].score)

    repeated = reciprocal_rank_fusion(
        [
            [
                _scored(by_id[CHUNK_A0], rank=1, stage="dense"),
                _scored(by_id[CHUNK_A0], rank=2, stage="dense"),
            ]
        ],
        k=60,
    )
    assert len(repeated) == 1
    assert repeated[0].score == pytest.approx(1.0 / 61)


def test_rrf_is_order_independent_for_scores(by_id: dict[str, Chunk]) -> None:
    dense = [_scored(by_id[CHUNK_A0], rank=1, stage="dense")]
    sparse = [_scored(by_id[CHUNK_B0], rank=1, stage="sparse")]
    forward = reciprocal_rank_fusion([dense, sparse], k=60)
    backward = reciprocal_rank_fusion([sparse, dense], k=60)
    assert [result.chunk_id for result in forward] == [result.chunk_id for result in backward]
    assert [result.score for result in forward] == [result.score for result in backward]
    with pytest.raises(ValueError, match="RRF k must be >= 1"):
        reciprocal_rank_fusion([dense], k=0)


def test_lexical_reranker_prefers_exact_identifier_and_phrase(by_id: dict[str, Chunk]) -> None:
    reranker = LexicalCrossEncoderReranker()
    assert reranker.name == DEFAULT_LEXICAL_MODEL
    assert reranker.enabled is True

    identifier_query = "RequestValidationError"
    assert reranker.score_pair(identifier_query, by_id[CHUNK_A0].text) > reranker.score_pair(
        identifier_query, by_id[CHUNK_A1].text
    )

    optional_query = "How do I declare a query parameter as optional?"
    assert reranker.score_pair(optional_query, by_id[CHUNK_B2].text) > reranker.score_pair(
        optional_query, by_id[CHUNK_C1].text
    )
    for score in (
        reranker.score_pair(identifier_query, by_id[CHUNK_A0].text),
        reranker.score_pair(optional_query, by_id[CHUNK_B2].text),
    ):
        assert 0.0 <= score <= 1.0


def test_reranker_truncates_to_k_and_marks_stage(by_id: dict[str, Chunk]) -> None:
    candidates = [
        _scored(by_id[CHUNK_C0], rank=1, stage="fused"),
        _scored(by_id[CHUNK_B0], rank=2, stage="fused"),
        _scored(by_id[CHUNK_A0], rank=3, stage="fused"),
    ]
    reranker = LexicalCrossEncoderReranker()
    results = reranker.rerank("How do I declare a query parameter as optional?", candidates, 2)

    assert len(results) == 2
    assert [result.rank for result in results] == [1, 2]
    assert all(result.stage == "reranked" for result in results)
    assert all(result.metadata["reranker"] == DEFAULT_LEXICAL_MODEL for result in results)
    assert all(result.metadata["rerank_enabled"] == "true" for result in results)
    with pytest.raises(ValueError, match="k must be >= 1"):
        reranker.rerank("q", candidates, 0)


def test_reranker_disabled_passes_fused_order_through(by_id: dict[str, Chunk]) -> None:
    candidates = [
        _scored(by_id[CHUNK_C0], rank=1, stage="fused", score=0.5),
        _scored(by_id[CHUNK_B0], rank=2, stage="fused", score=0.25),
        _scored(by_id[CHUNK_A0], rank=3, stage="fused", score=0.125),
    ]
    reranker = LexicalCrossEncoderReranker(enabled=False)
    assert reranker.enabled is False
    results = reranker.rerank("RequestValidationError", candidates, 2)

    assert [result.chunk_id for result in results] == [CHUNK_C0, CHUNK_B0]
    assert [result.score for result in results] == [0.5, 0.25]
    assert [result.rank for result in results] == [1, 2]
    assert all(result.metadata["reranker"] == "none" for result in results)
    assert all(result.metadata["rerank_enabled"] == "false" for result in results)


def test_get_reranker_honours_environment(make_settings: Any) -> None:
    enabled = get_reranker(make_settings())
    assert isinstance(enabled, LexicalCrossEncoderReranker)
    assert enabled.enabled is True

    disabled = get_reranker(make_settings(RERANK_ENABLED="false"))
    assert disabled.enabled is False
    assert isinstance(disabled, LexicalCrossEncoderReranker)

    bge = get_reranker(make_settings(RERANK_PROVIDER="bge"))
    assert isinstance(bge, BGEReranker)
    assert bge.name == "BAAI/bge-reranker-base"

    with pytest.raises(NotImplementedError, match="cohere"):
        get_reranker(make_settings(RERANK_PROVIDER="cohere"))


def test_bge_reranker_requires_the_ml_extra(by_id: dict[str, Chunk]) -> None:
    if importlib.util.find_spec("sentence_transformers") is not None:
        pytest.skip(
            "sentence-transformers is installed; the offline error path cannot be exercised"
        )
    reranker = BGEReranker()
    candidates = [_scored(by_id[CHUNK_A0], rank=1, stage="fused")]
    with pytest.raises(RuntimeError, match="ml"):
        reranker.rerank("RequestValidationError", candidates, 1)

    bypass = BGEReranker(enabled=False).rerank("RequestValidationError", candidates, 1)
    assert [result.chunk_id for result in bypass] == [CHUNK_A0]
    assert bypass[0].metadata["rerank_enabled"] == "false"


def test_pipeline_runs_the_full_funnel(
    chunks: tuple[Chunk, ...], make_settings: Any, tmp_path: Path
) -> None:
    settings = make_settings()
    pipeline = RetrievalPipeline.build(chunks, settings=settings, index_dir=tmp_path / "index")

    stages = pipeline.search_stages("How do I declare a query parameter as optional?")
    assert stages.rerank_enabled is True
    assert len(stages.dense) == settings.top_k_dense
    assert len(stages.sparse) == settings.top_k_sparse
    assert len(stages.fused) == settings.top_k_fused
    assert len(stages.reranked) == settings.top_k_rerank
    assert [result.stage for result in stages.reranked] == ["reranked"] * len(stages.reranked)

    retrieved = pipeline.retrieve("How do I declare a query parameter as optional?")
    assert [result.chunk_id for result in retrieved] == [
        result.chunk_id for result in stages.reranked
    ]


def test_sparse_rescues_exact_term_that_dense_missed(
    chunks: tuple[Chunk, ...], make_settings: Any, tmp_path: Path
) -> None:
    """With a small dense k, the identifier reaches the answer only through BM25."""
    settings = make_settings(RAG_TOP_K_DENSE="3", RAG_TOP_K_SPARSE="3")
    pipeline = RetrievalPipeline.build(chunks, settings=settings, index_dir=tmp_path / "index")
    result = diagnose(
        "RequestValidationError",
        expected_chunk_ids=[CHUNK_A0],
        query_id="q007",
        pipeline=pipeline,
    )
    payload = result.to_dict()

    assert CHUNK_A0 not in [r.chunk_id for r in pipeline.dense.search("RequestValidationError", 3)]
    assert payload["evidence"]["stage_hit"]["dense"] is False
    assert payload["evidence"]["stage_hit"]["sparse"] is True
    assert payload["evidence"]["stage_rank"]["dense"] is None
    assert payload["evidence"]["stage_rank"]["sparse"] == 1
    assert payload["evidence"]["failure_reason"] == "success"
    assert payload["stages"]["reranked"]["results"][0]["chunk_id"] == CHUNK_A0


def test_rerank_disabled_bypasses_the_reranker(
    chunks: tuple[Chunk, ...], make_settings: Any, tmp_path: Path
) -> None:
    query = "How do I declare a query parameter as optional?"
    enabled_settings = make_settings()
    disabled_settings = make_settings(RERANK_ENABLED="false")
    enabled = RetrievalPipeline.build(
        chunks, settings=enabled_settings, index_dir=tmp_path / "enabled"
    )
    disabled = RetrievalPipeline.build(
        chunks, settings=disabled_settings, index_dir=tmp_path / "disabled"
    )

    assert enabled.reranker.enabled is True
    assert disabled.reranker.enabled is False

    fused = enabled.search_stages(query).fused
    bypassed = disabled.search_stages(query)
    assert bypassed.rerank_enabled is False
    assert [result.chunk_id for result in bypassed.reranked] == [
        result.chunk_id for result in fused[: enabled_settings.top_k_rerank]
    ]
    assert [result.score for result in bypassed.reranked] == [
        result.score for result in fused[: enabled_settings.top_k_rerank]
    ]
    assert all(result.metadata["rerank_enabled"] == "false" for result in bypassed.reranked)

    overridden = enabled.search_stages(query, rerank_enabled=False)
    assert overridden.rerank_enabled is False
    assert [result.chunk_id for result in overridden.reranked] == [
        result.chunk_id for result in bypassed.reranked
    ]
    assert enabled.run(query).to_dict()["ablation"] == {"rerank_enabled": True}
    assert disabled.run(query).to_dict()["ablation"] == {"rerank_enabled": False}


def test_pipeline_is_deterministic_across_builds(
    chunks: tuple[Chunk, ...], make_settings: Any, tmp_path: Path
) -> None:
    settings = make_settings()
    first = RetrievalPipeline.build(chunks, settings=settings, index_dir=tmp_path / "a")
    second = RetrievalPipeline.build(chunks, settings=settings, index_dir=tmp_path / "b")

    query = "Which security scheme reads an API key from a header?"
    run_a = first.run(query, query_id="q012").to_dict()
    run_b = first.run(query, query_id="q012").to_dict()
    run_c = second.run(query, query_id="q012").to_dict()

    assert canonical_hash(run_a) == canonical_hash(run_b) == canonical_hash(run_c)
    assert json.dumps(run_a, sort_keys=True) == json.dumps(run_c, sort_keys=True)


_TOP_KEYS = {"schema_version", "query", "query_id", "stages", "evidence", "ablation", "timings_ms"}
_STAGE_KEYS = {
    "dense": {"k", "results"},
    "sparse": {"k", "results"},
    "fused": {"k", "k_rrf", "results"},
    "reranked": {"k", "enabled", "results"},
}
_EVIDENCE_KEYS = {
    "is_answerable",
    "expected_chunk_ids",
    "expected_doc_ids",
    "stage_hit",
    "stage_rank",
    "first_failure_stage",
    "failure_reason",
}
_RESULT_KEYS = {"chunk_id", "doc_id", "rank", "score", "text_sha256"}


def test_diagnose_to_dict_matches_schema_key_sets(
    chunks: tuple[Chunk, ...], by_id: dict[str, Chunk], make_settings: Any, tmp_path: Path
) -> None:
    pipeline = RetrievalPipeline.build(
        chunks, settings=make_settings(), index_dir=tmp_path / "index"
    )
    result = pipeline.run("How do I declare a query parameter as optional?", query_id="q012")
    payload = result.to_dict()

    assert set(payload) == _TOP_KEYS
    assert payload["schema_version"] == "1.0"
    assert payload["query"] == "How do I declare a query parameter as optional?"
    assert payload["query_id"] == "q012"
    assert payload["timings_ms"] is None
    assert set(payload["stages"]) == set(_STAGE_KEYS)
    for stage, keys in _STAGE_KEYS.items():
        assert set(payload["stages"][stage]) == keys, stage
    assert payload["stages"]["fused"]["k_rrf"] == 60
    assert payload["stages"]["reranked"]["enabled"] is True
    assert set(payload["evidence"]) == _EVIDENCE_KEYS
    assert payload["ablation"] == {"rerank_enabled": True}

    assert payload["stages"]["dense"]["results"]
    for result_payload in (
        payload["stages"]["dense"]["results"]
        + payload["stages"]["sparse"]["results"]
        + payload["stages"]["fused"]["results"]
        + payload["stages"]["reranked"]["results"]
    ):
        assert set(result_payload) == _RESULT_KEYS

        assert result_payload["score"] == round(result_payload["score"], 6)
        chunk = by_id[result_payload["chunk_id"]]
        assert result_payload["text_sha256"] == sha256_text(chunk.text)
        assert result_payload["doc_id"] == chunk.doc_id


def test_diagnose_without_pipeline_is_rejected(make_settings: Any) -> None:
    with pytest.raises(ValueError, match="requires a built RetrievalPipeline"):
        diagnose("anything", settings=make_settings())


def _diagnose_with_stub(
    make_settings: Any,
    by_id: dict[str, Chunk],
    *,
    dense: Sequence[str] = (),
    sparse: Sequence[str] = (),
    fused: Sequence[str] = (),
    reranked: Sequence[str] = (),
    expected: Sequence[str] = (),
    is_answerable: bool = True,
) -> dict[str, Any]:
    stub = _StubPipeline(
        make_settings(),
        dense=dense,
        sparse=sparse,
        fused=fused,
        reranked=reranked,
        by_id=by_id,
    )
    return diagnose(
        "test query",
        expected_chunk_ids=expected,
        is_answerable=is_answerable,
        query_id="q001",
        pipeline=stub,
    ).to_dict()


@pytest.mark.parametrize(
    (
        "case",
        "dense",
        "sparse",
        "fused",
        "reranked",
        "expected",
        "is_answerable",
        "reason",
        "stage",
    ),
    [
        (
            "success",
            (CHUNK_A0,),
            (),
            (CHUNK_A0,),
            (CHUNK_A0,),
            (CHUNK_A0,),
            True,
            "success",
            None,
        ),
        (
            "reranker_filtered",
            (CHUNK_A0,),
            (),
            (CHUNK_A0,),
            (CHUNK_B0,),
            (CHUNK_A0,),
            True,
            "reranker_filtered",
            "rerank",
        ),
        (
            "retrieval_miss",
            (CHUNK_B0,),
            (CHUNK_C0,),
            (CHUNK_B0,),
            (CHUNK_B0,),
            (CHUNK_A0,),
            True,
            "retrieval_miss",
            "dense+sparse",
        ),
        (
            "dense_miss",
            (),
            (CHUNK_A0,),
            (),
            (),
            (CHUNK_A0,),
            True,
            "dense_miss",
            "dense",
        ),
        (
            "sparse_miss",
            (CHUNK_A0,),
            (),
            (),
            (),
            (CHUNK_A0,),
            True,
            "sparse_miss",
            "sparse",
        ),
        (
            "fusion_lost",
            (CHUNK_A0,),
            (CHUNK_A0,),
            (CHUNK_B0,),
            (CHUNK_B0,),
            (CHUNK_A0,),
            True,
            "fusion_lost",
            "fusion",
        ),
        (
            "not_applicable",
            (CHUNK_B0,),
            (CHUNK_B0,),
            (CHUNK_B0,),
            (CHUNK_B0,),
            (),
            False,
            "not_applicable",
            None,
        ),
        (
            "no_evidence_defined",
            (CHUNK_B0,),
            (CHUNK_B0,),
            (CHUNK_B0,),
            (CHUNK_B0,),
            (),
            True,
            "no_evidence_defined",
            None,
        ),
    ],
)
def test_failure_reason_decision_table(
    make_settings: Any,
    by_id: dict[str, Chunk],
    case: str,
    dense: Sequence[str],
    sparse: Sequence[str],
    fused: Sequence[str],
    reranked: Sequence[str],
    expected: Sequence[str],
    is_answerable: bool,
    reason: str,
    stage: str | None,
) -> None:
    payload = _diagnose_with_stub(
        make_settings,
        by_id,
        dense=dense,
        sparse=sparse,
        fused=fused,
        reranked=reranked,
        expected=expected,
        is_answerable=is_answerable,
    )
    assert payload["evidence"]["failure_reason"] == reason, case
    assert payload["evidence"]["first_failure_stage"] == stage, case


def test_stage_hit_and_rank_report_the_best_expected_chunk(
    make_settings: Any, by_id: dict[str, Chunk]
) -> None:
    payload = _diagnose_with_stub(
        make_settings,
        by_id,
        dense=(CHUNK_B0, CHUNK_A0),
        sparse=(CHUNK_C0, CHUNK_D0, CHUNK_A0),
        fused=(CHUNK_A0, CHUNK_B0),
        reranked=(CHUNK_B0,),
        expected=(CHUNK_A0, CHUNK_B1),
    )
    evidence = payload["evidence"]
    assert evidence["stage_hit"] == {
        "dense": True,
        "sparse": True,
        "fused": True,
        "reranked": False,
    }
    assert evidence["stage_rank"] == {
        "dense": 2,
        "sparse": 3,
        "fused": 1,
        "reranked": None,
    }
    assert evidence["expected_chunk_ids"] == sorted([CHUNK_A0, CHUNK_B1])
    assert evidence["expected_doc_ids"] == sorted([DOC_A, DOC_B])
    assert evidence["failure_reason"] == "reranker_filtered"


def test_hit_requires_rank_within_the_stage_k(make_settings: Any, by_id: dict[str, Chunk]) -> None:
    stub = _StubPipeline(
        make_settings(RAG_TOP_K_RERANK="3"),
        dense=(),
        sparse=(),
        fused=(),
        reranked=(CHUNK_B0, CHUNK_C0, CHUNK_D0, CHUNK_A0),
        by_id=by_id,
    )
    payload = diagnose("test query", expected_chunk_ids=[CHUNK_A0], pipeline=stub).to_dict()
    assert payload["evidence"]["stage_hit"]["reranked"] is False
    assert payload["evidence"]["stage_rank"]["reranked"] is None
    assert payload["evidence"]["failure_reason"] == "retrieval_miss"


def test_unanswerable_query_is_not_applicable(make_settings: Any, by_id: dict[str, Chunk]) -> None:
    stub = _StubPipeline(
        make_settings(),
        dense=(CHUNK_A0,),
        sparse=(CHUNK_A0,),
        fused=(CHUNK_A0,),
        reranked=(CHUNK_A0,),
        by_id=by_id,
    )
    payload = diagnose("unanswerable?", is_answerable=False, pipeline=stub).to_dict()
    assert payload["evidence"]["failure_reason"] == "not_applicable"
    assert payload["evidence"]["first_failure_stage"] is None
    assert payload["evidence"]["expected_chunk_ids"] == []
    assert payload["evidence"]["expected_doc_ids"] == []


def test_expected_chunk_ids_are_sorted_and_deduplicated(
    make_settings: Any, by_id: dict[str, Chunk]
) -> None:
    stub = _StubPipeline(
        make_settings(),
        dense=(CHUNK_A0,),
        sparse=(CHUNK_A0,),
        fused=(CHUNK_A0,),
        reranked=(CHUNK_A0,),
        by_id=by_id,
    )
    payload = diagnose(
        "test query",
        expected_chunk_ids=[CHUNK_A0, CHUNK_A0, CHUNK_B0],
        pipeline=stub,
    ).to_dict()
    assert payload["evidence"]["expected_chunk_ids"] == sorted([CHUNK_A0, CHUNK_B0])
