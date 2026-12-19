"""Tests for ingestion and chunking."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from chunking.chunk_compare import compare_strategies, main
from chunking.chunking import (
    DEFAULT_CHUNK_SIZE_TOKENS,
    chunk_all,
    chunk_document,
)
from common.io import read_json, read_models, write_models
from common.text import normalize_text, split_paragraphs
from common.types import (
    Chunk,
    Document,
    Evidence,
    GoldenQuestion,
    QueryType,
    Strategy,
    make_chunk_id,
    make_doc_id,
    sha256_text,
)
from ingest.ingest import load_corpus, write_documents
from llm.tokenizer import count_tokens

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_ROOT = REPO_ROOT / "data" / "raw"
STRATEGIES = (Strategy.FIXED, Strategy.RECURSIVE, Strategy.SEMANTIC)
STRATEGY_NAMES = ("fixed", "recursive", "semantic")
SAMPLE_PATHS = (
    "docs/about/index.md",
    "docs/features.md",
    "docs_src/sql_databases/tutorial002.py",
)


@pytest.fixture(scope="module")
def corpus_docs() -> list[Document]:
    if not CORPUS_ROOT.is_dir():
        pytest.skip(f"pinned corpus missing at {CORPUS_ROOT}")
    return load_corpus(CORPUS_ROOT)


@pytest.fixture(scope="module")
def sample_docs(corpus_docs: list[Document]) -> list[Document]:
    by_path = {doc.source_path: doc for doc in corpus_docs}
    missing = [path for path in SAMPLE_PATHS if path not in by_path]
    assert not missing, f"sample documents missing from corpus: {missing}"
    return [by_path[path] for path in SAMPLE_PATHS]


def _make_doc(
    text: str, *, source_path: str = "docs/synthetic.md", fmt: str = "markdown"
) -> Document:
    normalized = normalize_text(text)
    return Document(
        doc_id=make_doc_id(source_path),
        source_path=source_path,
        title="Synthetic",
        text=normalized,
        char_count=len(normalized),
        token_count=count_tokens(normalized),
        content_sha256=sha256_text(normalized),
        metadata={"format": fmt, "section_count": 0, "headings": []},
    )


def _assert_offsets_exact(doc: Document, chunks: list[Chunk]) -> None:
    """Every chunk must be an exact, trimmed, strictly increasing slice of the doc."""
    previous_start = -1
    for ordinal, chunk in enumerate(chunks):
        assert chunk.ordinal == ordinal
        assert chunk.doc_id == doc.doc_id
        assert chunk.chunk_id == make_chunk_id(chunk.strategy, doc.doc_id, ordinal)
        assert 0 <= chunk.char_start < chunk.char_end <= len(doc.text)
        assert chunk.char_start > previous_start
        previous_start = chunk.char_start
        assert doc.text[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.text == chunk.text.strip()
        assert chunk.char_count == len(chunk.text)
        assert chunk.token_count == count_tokens(chunk.text)
        assert chunk.content_sha256 == sha256_text(chunk.text)
        assert chunk.metadata["section_heading"]
        assert isinstance(chunk.metadata["overlap_tokens"], int)


def test_load_corpus_matches_pinned_manifest(corpus_docs: list[Document]) -> None:
    manifest = read_json(CORPUS_ROOT / "manifest.json")
    assert isinstance(manifest, dict)

    assert len(corpus_docs) == manifest["file_count"] == 426
    assert {doc.source_path for doc in corpus_docs} == set(manifest["files"])
    formats = Counter(str(doc.metadata["format"]) for doc in corpus_docs)
    assert formats == {
        "markdown": manifest["file_count_by_format"]["markdown"],
        "python": manifest["file_count_by_format"]["python"],
    }
    assert formats == {"markdown": 159, "python": 267}
    assert [doc.doc_id for doc in corpus_docs] == sorted(doc.doc_id for doc in corpus_docs)


def test_document_invariants(corpus_docs: list[Document]) -> None:
    seen_paths: set[str] = set()
    for doc in corpus_docs:
        assert doc.doc_id == make_doc_id(doc.source_path)
        assert doc.source_path not in seen_paths
        seen_paths.add(doc.source_path)
        assert "\\" not in doc.source_path
        assert doc.char_count == len(doc.text)
        assert doc.text == normalize_text(doc.text)
        assert doc.token_count == count_tokens(doc.text)
        assert doc.content_sha256 == sha256_text(doc.text)
        assert doc.title.strip()
        assert "\r" not in doc.text
        assert not doc.text.startswith("\ufeff")
        headings = doc.metadata["headings"]
        assert isinstance(headings, list)
        assert doc.metadata["section_count"] == len(headings)
        assert all(isinstance(heading, str) and heading for heading in headings)


def test_titles_and_fence_aware_headings(corpus_docs: list[Document]) -> None:
    by_path = {doc.source_path: doc for doc in corpus_docs}

    about = by_path["docs/about/index.md"]
    assert about.title == "About"
    assert about.metadata["headings"] == ["About"]

    docker = by_path["docs/deployment/docker.md"]
    headings = docker.metadata["headings"]
    assert isinstance(headings, list)
    assert "Use `CMD` - Exec Form" in headings

    assert not any(str(heading).startswith("CMD [") for heading in headings)
    assert "(1)!" not in headings

    python_doc = by_path["docs_src/additional_responses/tutorial001.py"]
    assert python_doc.title == "tutorial001"
    assert python_doc.metadata["headings"] == ["Item", "Message", "read_item"]
    assert python_doc.metadata["section_count"] == 3


def test_load_corpus_rejects_empty_file_and_missing_root(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "docs").mkdir(parents=True)
    (corpus / "docs" / "empty.md").write_text("   \n\n\t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty after normalisation"):
        load_corpus(corpus)
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "does-not-exist")


def test_write_documents_roundtrip(tmp_path: Path, corpus_docs: list[Document]) -> None:
    out = tmp_path / "documents.jsonl"
    subset = list(reversed(corpus_docs[:5]))
    assert write_documents(subset, out) == 5

    rows = read_models(out, Document)
    assert rows == sorted(subset, key=lambda doc: doc.doc_id)
    assert [doc.doc_id for doc in rows] == sorted(doc.doc_id for doc in subset)
    text = out.read_text(encoding="utf-8")
    assert "\r\n" not in text
    assert text.endswith("\n")
    assert len(text.splitlines()) == 5

    with pytest.raises(ValueError, match="duplicate doc_id"):
        write_documents([subset[0], subset[0]], tmp_path / "duplicates.jsonl")


def test_offsets_roundtrip_all_strategies(sample_docs: list[Document]) -> None:
    for doc in sample_docs:
        for strategy in STRATEGIES:
            chunks = chunk_document(doc, strategy, seed=42)
            assert chunks, f"{strategy.value} produced no chunks for {doc.source_path}"
            assert all(chunk.strategy is strategy for chunk in chunks)
            _assert_offsets_exact(doc, chunks)


def test_chunk_all_is_sorted_and_within_budget(corpus_docs: list[Document]) -> None:
    docs_by_id = {doc.doc_id: doc for doc in corpus_docs}
    for strategy in (Strategy.FIXED, Strategy.RECURSIVE):
        chunks = chunk_all(corpus_docs, strategy, seed=42)
        assert len(chunks) > 100
        assert [(chunk.doc_id, chunk.ordinal) for chunk in chunks] == sorted(
            (chunk.doc_id, chunk.ordinal) for chunk in chunks
        )
        by_doc: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            assert chunk.token_count <= DEFAULT_CHUNK_SIZE_TOKENS
            overlap = chunk.metadata["overlap_tokens"]
            assert isinstance(overlap, int)
            assert 0 <= overlap < DEFAULT_CHUNK_SIZE_TOKENS
            assert docs_by_id[chunk.doc_id].text[chunk.char_start : chunk.char_end] == chunk.text
            by_doc.setdefault(chunk.doc_id, []).append(chunk)
        assert set(by_doc) == set(docs_by_id)
        for doc_chunks in by_doc.values():
            assert [chunk.ordinal for chunk in doc_chunks] == list(range(len(doc_chunks)))
            assert doc_chunks[0].metadata["overlap_tokens"] == 0
            starts = [chunk.char_start for chunk in doc_chunks]
            assert starts == sorted(starts) and len(set(starts)) == len(starts)


def test_small_budget_is_never_exceeded(sample_docs: list[Document]) -> None:
    for doc in sample_docs:
        for strategy in STRATEGIES:
            chunks = chunk_document(
                doc, strategy, seed=42, chunk_size_tokens=64, chunk_overlap_tokens=8
            )
            assert chunks
            _assert_offsets_exact(doc, chunks)
            for chunk in chunks:
                assert chunk.token_count <= 64
                overlap = chunk.metadata["overlap_tokens"]
                assert isinstance(overlap, int)
                assert overlap < 64


def test_same_seed_is_identical(sample_docs: list[Document]) -> None:
    for strategy in STRATEGIES:
        first = chunk_all(sample_docs, strategy, seed=42)
        second = chunk_all(sample_docs, strategy, seed=42)
        signature = [
            (chunk.chunk_id, chunk.char_start, chunk.char_end, chunk.text, chunk.token_count)
            for chunk in first
        ]
        assert signature == [
            (chunk.chunk_id, chunk.char_start, chunk.char_end, chunk.text, chunk.token_count)
            for chunk in second
        ]

        other = chunk_all(sample_docs, strategy, seed=7)
        assert [(chunk.chunk_id, chunk.char_start, chunk.char_end) for chunk in other] == [
            (chunk.chunk_id, chunk.char_start, chunk.char_end) for chunk in first
        ]


def test_recursive_respects_paragraph_boundaries_where_fixed_does_not() -> None:
    paragraph = " ".join(["abcd"] * 60)
    doc = _make_doc("\n\n".join([paragraph] * 3))
    paragraph_spans = list(split_paragraphs(doc.text))
    assert len(paragraph_spans) == 3

    recursive = chunk_document(
        doc, "recursive", seed=42, chunk_size_tokens=100, chunk_overlap_tokens=0
    )
    assert [(chunk.char_start, chunk.char_end) for chunk in recursive] == paragraph_spans
    assert [chunk.text for chunk in recursive] == [
        doc.text[start:end] for start, end in paragraph_spans
    ]

    fixed = chunk_document(doc, "fixed", seed=42, chunk_size_tokens=100, chunk_overlap_tokens=0)
    paragraph_ends = {end for _, end in paragraph_spans}
    assert fixed
    assert any(chunk.char_end not in paragraph_ends for chunk in fixed)
    _assert_offsets_exact(doc, fixed)


def test_semantic_chunker_is_positive_and_stable(sample_docs: list[Document]) -> None:
    doc = sample_docs[1]
    chunks = chunk_document(doc, Strategy.SEMANTIC, seed=42)
    assert len(chunks) > 1
    assert chunk_document(doc, Strategy.SEMANTIC, seed=42) == chunks
    _assert_offsets_exact(doc, chunks)


def test_invalid_parameters_are_rejected(sample_docs: list[Document]) -> None:
    doc = sample_docs[0]
    with pytest.raises(ValueError):
        chunk_document(doc, "not-a-strategy", seed=42)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chunk_size_tokens"):
        chunk_document(doc, "fixed", seed=42, chunk_size_tokens=0)
    with pytest.raises(ValueError, match="chunk_overlap_tokens"):
        chunk_document(doc, "fixed", seed=42, chunk_size_tokens=64, chunk_overlap_tokens=64)
    with pytest.raises(ValueError, match="chunk_overlap_tokens"):
        chunk_document(doc, "fixed", seed=42, chunk_size_tokens=64, chunk_overlap_tokens=-1)


def test_compare_strategies_schema(sample_docs: list[Document], tmp_path: Path) -> None:
    missing_golden = tmp_path / "absent.jsonl"
    report = compare_strategies(
        sample_docs, seed=42, golden_path=missing_golden, sweep_sizes=(128, 512)
    )

    assert report["schema_version"] == "1.0"
    assert report["seed"] == 42
    assert report["chunk_size_tokens"] == DEFAULT_CHUNK_SIZE_TOKENS
    assert report["corpus"]["n_documents"] == len(sample_docs)
    assert set(report["corpus"]["n_by_format"]) == {"markdown", "python"}
    assert report["golden"]["available"] is False
    assert report["golden"]["note"]
    assert set(report["strategies"]) == set(STRATEGY_NAMES)

    edges = [0, 64, 128, 256, 512, 1024, 2048]
    for block in report["strategies"].values():
        histogram = block["histogram"]
        assert histogram["bucket_edges"] == edges
        assert len(histogram["bucket_counts"]) == len(edges)
        assert block["chunk_count"] == sum(histogram["bucket_counts"]) > 0
        tokens = block["tokens"]
        assert tokens["min"] is not None and tokens["max"] is not None
        assert tokens["max"] <= DEFAULT_CHUNK_SIZE_TOKENS
        assert block["pct_under_64_tokens"] is not None
        assert block["pct_over_512_tokens"] == 0.0
        assert set(block["per_format"]) == {"markdown", "python"}
        assert (
            sum(entry["chunk_count"] for entry in block["per_format"].values())
            == block["chunk_count"]
        )
        sufficiency = block["self_sufficiency"]
        assert sufficiency["available"] is False
        assert sufficiency["per_anchor"]["pct_single_chunk"] is None
        assert sufficiency["per_anchor_single_chunk_rate"] is None
        assert sufficiency["per_question_single_chunk_rate"] is None
        assert sufficiency["per_question"]["n"] == 0
        assert sufficiency["by_query_type"] == {}
        assert sufficiency["unresolved_evidence"] == []

    sweep = report["sweep"]
    assert sweep["sizes"] == [128, 512]
    assert [(row["chunk_size_tokens"], row["strategy"]) for row in sweep["rows"]] == [
        (size, name) for size in (128, 512) for name in STRATEGY_NAMES
    ]
    assert all(row["chunk_count"] > 0 for row in sweep["rows"])
    assert json.dumps(report)

    again = compare_strategies(
        sample_docs, seed=42, golden_path=missing_golden, sweep_sizes=(128, 512)
    )
    assert again == report


def test_compare_strategies_with_golden(sample_docs: list[Document], tmp_path: Path) -> None:
    doc = sample_docs[1]
    anchor = doc.text[0:120]
    assert 20 <= len(anchor) <= 400

    golden_path = tmp_path / "qa.jsonl"
    write_models(
        golden_path,
        [
            GoldenQuestion(
                qid="q001",
                question="What is described at the very start of this page?",
                query_type=QueryType.LOOKUP,
                reference_answer="the opening section",
                is_answerable=True,
                evidence=(Evidence(doc_id=doc.doc_id, anchor_text=anchor, char_start=0),),
            ),
            GoldenQuestion(
                qid="q002",
                question="A question whose anchor cannot be found.",
                query_type=QueryType.EXACT_TERM,
                reference_answer="unfindable",
                is_answerable=True,
                evidence=(
                    Evidence(
                        doc_id=doc.doc_id,
                        anchor_text="this anchor text does not occur in any corpus document",
                        char_start=0,
                    ),
                ),
            ),
            GoldenQuestion(
                qid="q003",
                question="A question with no answer in the corpus.",
                query_type=QueryType.UNANSWERABLE,
                reference_answer="I cannot answer that from the corpus.",
                is_answerable=False,
            ),
        ],
    )

    report = compare_strategies(
        sample_docs, seed=42, golden_path=golden_path, sweep_sizes=(128, 256, 512)
    )
    assert report["golden"]["available"] is True
    assert report["golden"]["n_questions"] == 3
    assert report["golden"]["n_answerable"] == 2
    assert report["golden"]["n_unanswerable"] == 1

    for block in report["strategies"].values():
        sufficiency = block["self_sufficiency"]
        assert sufficiency["available"] is True
        assert sufficiency["per_question"]["n"] == 1
        assert sufficiency["per_anchor"]["n"] == 1
        assert sufficiency["per_question"]["pct_single_chunk"] == 100.0
        assert sufficiency["per_question_single_chunk_rate"] == 100.0
        assert sufficiency["per_anchor_single_chunk_rate"] == 100.0
        assert sufficiency["pct_not_in_any_chunk"] == 0.0
        assert sufficiency["pct_split_across_boundary"] == 0.0
        assert len(sufficiency["unresolved_evidence"]) == 1
        assert "q002" in sufficiency["unresolved_evidence"][0]
        assert set(sufficiency["by_query_type"]) == {
            "lookup",
            "synthesis",
            "exact_term",
            "unanswerable",
        }
        assert sufficiency["by_query_type"]["lookup"]["n"] == 1
        assert sufficiency["by_query_type"]["lookup"]["pct_single_chunk"] == 100.0
        assert sufficiency["by_query_type"]["synthesis"]["n"] == 0


def test_main_writes_a_report(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "docs").mkdir(parents=True)
    (corpus / "docs" / "page.md").write_text(
        "# Page\n\nA short page with a heading and some prose.\n\n## Second\n\nMore prose here.\n",
        encoding="utf-8",
    )
    (corpus / "src").mkdir()
    (corpus / "src" / "example.py").write_text(
        '"""Example module."""\n\n\ndef add(a: int, b: int) -> int:\n    return a + b\n',
        encoding="utf-8",
    )
    out = tmp_path / "chunk_comparison.json"
    code = main(
        [
            "--corpus",
            str(corpus),
            "--golden",
            str(tmp_path / "absent.jsonl"),
            "--out",
            str(out),
            "--seed",
            "42",
            "--sweep-sizes",
            "128,512",
        ]
    )
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["corpus"]["n_documents"] == 2
    assert payload["golden"]["available"] is False
    assert len(payload["sweep"]["rows"]) == 6
    assert payload["strategies"]["fixed"]["chunk_count"] > 0

    missing = main(["--corpus", str(tmp_path / "absent-corpus"), "--out", str(out)])
    assert missing == 1
