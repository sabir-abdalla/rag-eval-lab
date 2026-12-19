"""Tests for the shared foundation (`src/common`)."""

from __future__ import annotations

import json

import pytest

from common import config as config_module
from common.config import Settings, reset_settings_cache
from common.io import (
    canonical_hash,
    read_jsonl,
    read_models,
    stable_float,
    write_jsonl,
    write_models,
)
from common.lexicon import content_tokens, stem, word_tokens
from common.seed import derive_seed, numpy_rng, seeded_rng
from common.text import extract_headings, first_h1, normalize_text, split_paragraphs
from common.types import (
    Chunk,
    Document,
    Evidence,
    GoldenQuestion,
    QueryType,
    ScoredChunk,
    Strategy,
    make_chunk_id,
    make_doc_id,
    sha256_text,
)


def test_make_doc_id_is_deterministic_and_path_derived() -> None:
    first = make_doc_id("docs/tutorial/body.md")
    assert first == make_doc_id("docs/tutorial/body.md")
    assert first.startswith("doc_")
    assert len(first) == len("doc_") + 12
    assert first != make_doc_id("docs/tutorial/query-params.md")


def test_make_chunk_id_format() -> None:
    assert make_chunk_id(Strategy.RECURSIVE, "doc_0123456789ab", 3) == (
        "recursive/doc_0123456789ab/0003"
    )
    assert make_chunk_id("fixed", "doc_0123456789ab", 0) == "fixed/doc_0123456789ab/0000"


def _document(
    text: str = "hello world, this is a document body", path: str = "docs/a.md"
) -> Document:
    return Document(
        doc_id=make_doc_id(path),
        source_path=path,
        title="A",
        text=text,
        char_count=len(text),
        token_count=5,
        content_sha256=sha256_text(text),
        metadata={"format": "markdown"},
    )


def _chunk(doc: Document, start: int, end: int, ordinal: int = 0) -> Chunk:
    body = doc.text[start:end]
    return Chunk(
        chunk_id=make_chunk_id(Strategy.RECURSIVE, doc.doc_id, ordinal),
        doc_id=doc.doc_id,
        strategy=Strategy.RECURSIVE,
        ordinal=ordinal,
        text=body,
        char_start=start,
        char_end=end,
        char_count=len(body),
        token_count=3,
        content_sha256=sha256_text(body),
    )


def test_document_rejects_inconsistent_char_count() -> None:
    with pytest.raises(ValueError, match="char_count"):
        Document(
            doc_id=make_doc_id("docs/a.md"),
            source_path="docs/a.md",
            title="A",
            text="abc",
            char_count=99,
            token_count=1,
            content_sha256=sha256_text("abc"),
        )


def test_document_rejects_windows_separators_and_escapes() -> None:
    with pytest.raises(ValueError, match="POSIX"):
        _document(path="docs\\a.md")
    with pytest.raises(ValueError, match="escape"):
        _document(path="../outside.md")


def test_document_rejects_mismatched_doc_id() -> None:
    with pytest.raises(ValueError, match="doc_id does not match"):
        Document(
            doc_id="doc_000000000000",
            source_path="docs/a.md",
            title="A",
            text="abc",
            char_count=3,
            token_count=1,
            content_sha256=sha256_text("abc"),
        )


def test_chunk_span_helpers() -> None:
    doc = _document()
    chunk = _chunk(doc, 0, 5)
    assert chunk.span == (0, 5)
    assert chunk.covers(1, 4)
    assert not chunk.covers(4, 6)
    assert doc.text[chunk.char_start : chunk.char_end] == chunk.text


def test_chunk_rejects_non_positive_span() -> None:
    doc = _document()
    with pytest.raises(ValueError, match="non-positive span"):
        Chunk(
            chunk_id=make_chunk_id(Strategy.RECURSIVE, doc.doc_id, 0),
            doc_id=doc.doc_id,
            strategy=Strategy.RECURSIVE,
            ordinal=0,
            text="abc",
            char_start=5,
            char_end=5,
            char_count=3,
            token_count=1,
            content_sha256=sha256_text("abc"),
        )


def test_chunk_rejects_wrong_chunk_id() -> None:
    doc = _document()
    with pytest.raises(ValueError, match="chunk_id"):
        Chunk(
            chunk_id="recursive/wrong/0000",
            doc_id=doc.doc_id,
            strategy=Strategy.RECURSIVE,
            ordinal=0,
            text=doc.text[:5],
            char_start=0,
            char_end=5,
            char_count=5,
            token_count=1,
            content_sha256=sha256_text(doc.text[:5]),
        )


def test_chunk_is_frozen() -> None:
    from pydantic import ValidationError

    chunk = _chunk(_document(), 0, 5)
    with pytest.raises(ValidationError):
        chunk.ordinal = 7  # type: ignore[misc]


def test_unanswerable_must_not_carry_evidence() -> None:
    with pytest.raises(ValueError, match="must not carry evidence"):
        GoldenQuestion(
            qid="q001",
            question="Is this question long enough?",
            query_type=QueryType.UNANSWERABLE,
            reference_answer="no",
            is_answerable=False,
            evidence=(Evidence(doc_id="doc_0123456789ab", anchor_text="x" * 25),),
        )


def test_answerable_requires_evidence() -> None:
    with pytest.raises(ValueError, match="requires at least one evidence"):
        GoldenQuestion(
            qid="q001",
            question="Is this question long enough?",
            query_type=QueryType.LOOKUP,
            reference_answer="a",
            is_answerable=True,
        )


def test_synthesis_requires_two_documents() -> None:
    same_doc = (
        Evidence(doc_id="doc_111111111111", anchor_text="a" * 25),
        Evidence(doc_id="doc_111111111111", anchor_text="b" * 25),
    )
    with pytest.raises(ValueError, match=r">= 2 documents"):
        GoldenQuestion(
            qid="q002",
            question="Does this synthesis question cite enough?",
            query_type=QueryType.SYNTHESIS,
            reference_answer="a",
            is_answerable=True,
            evidence=same_doc,
        )


def test_anchor_text_length_is_bounded() -> None:
    with pytest.raises(ValueError):
        Evidence(doc_id="doc_111111111111", anchor_text="too short")


def test_stable_float_collapses_negative_zero() -> None:
    assert stable_float(-0.0) == 0.0
    assert str(stable_float(-0.0)) == "0.0"
    assert stable_float(0.1234564) == 0.123456


def test_jsonl_roundtrip_and_sorted_keys(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    rows = [{"b": 1, "a": 2}, {"a": 3}]
    assert write_jsonl(path, rows) == 2
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0] == json.dumps({"a": 2, "b": 1}, sort_keys=True)
    assert read_jsonl(path) == rows
    assert text.endswith("\n")


def test_jsonl_skips_blank_lines(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n\n{"a": 2}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"a": 1}, {"a": 2}]


def test_jsonl_rejects_non_object(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a JSON object"):
        read_jsonl(path)


def test_models_roundtrip(tmp_path) -> None:
    doc = _document()
    path = tmp_path / "docs.jsonl"
    assert write_models(path, [doc]) == 1
    assert read_models(path, Document) == [doc]


def test_canonical_hash_is_order_independent() -> None:
    assert canonical_hash({"a": 1, "b": 2}) == canonical_hash({"b": 2, "a": 1})
    assert canonical_hash({"a": 1}) != canonical_hash({"a": 2})


def test_derive_seed_is_stable_and_labelled() -> None:
    assert derive_seed(42, "chunking") == derive_seed(42, "chunking")
    assert derive_seed(42, "chunking") != derive_seed(42, "embedding")
    assert derive_seed(42) != derive_seed(43)


def test_seeded_rng_reproducible() -> None:
    a = [seeded_rng(42, "x").random() for _ in range(3)]
    b = [seeded_rng(42, "x").random() for _ in range(3)]
    assert a == b


def test_numpy_rng_reproducible() -> None:
    first = numpy_rng(42, "x").integers(0, 1000, size=5).tolist()
    second = numpy_rng(42, "x").integers(0, 1000, size=5).tolist()
    assert first == second


def test_normalize_text_handles_bom_and_crlf() -> None:
    raw = "\ufeffline one  \r\n\r\n\r\nline two\t\r\n"
    assert normalize_text(raw) == "line one\n\nline two"


def test_normalize_text_nfkc() -> None:
    assert normalize_text("caf\u00e9") == "caf\u00e9"
    assert normalize_text("\uff21\uff22") == "AB"


def test_split_paragraphs_offsets_are_exact() -> None:
    text = "first block\n\nsecond block\n\nthird"
    spans = list(split_paragraphs(text))
    assert [text[start:end] for start, end in spans] == ["first block", "second block", "third"]


def test_headings_extraction() -> None:
    text = "# Title\n\n## Section\n\nbody\n\n### Deep\n"
    assert extract_headings(text) == ["Title", "Section", "Deep"]
    assert first_h1(text) == "Title"


def test_first_h1_ignores_deeper_levels() -> None:
    assert first_h1("## Sub\n\n# Real\n") == "Real"
    assert first_h1("no headings") is None


def test_word_tokens_lowercases_and_splits() -> None:
    assert word_tokens("FastAPI, HTTPException v2!") == ["fastapi", "httpexception", "v2"]


def test_content_tokens_drops_stopwords() -> None:
    tokens = content_tokens("The quick brown fox is in the garden")
    assert "the" not in tokens
    assert "is" not in tokens
    assert "quick" in tokens


def test_stemming_merges_inflections() -> None:
    assert stem("retrieving") == stem("retrieved")
    assert stem("documents") == stem("document")
    assert stem("queries") == stem("query")


def test_content_tokens_stemming_toggle() -> None:
    assert content_tokens("documents", use_stemming=False) == ["documents"]
    assert content_tokens("documents", use_stemming=True) == [stem("documents")]


def test_settings_defaults_are_offline_and_deterministic() -> None:
    settings = Settings.load(env={}, settings_file=None)
    assert settings.llm_provider == "deterministic"
    assert settings.embedding_provider == "hashing"
    assert settings.rerank_enabled is True
    assert settings.rrf_k == 60
    assert settings.seed == 42


def test_env_overrides_yaml(tmp_path) -> None:
    settings_file = tmp_path / "settings.yaml"
    settings_file.write_text("seed: 7\nrerank_enabled: false\n", encoding="utf-8")
    settings = Settings.load(env={"RAG_SEED": "11"}, settings_file=settings_file)
    assert settings.seed == 11
    assert settings.rerank_enabled is False


def test_yaml_applies_when_env_absent(tmp_path) -> None:
    settings_file = tmp_path / "settings.yaml"
    settings_file.write_text("seed: 7\nrrf_k: 30\n", encoding="utf-8")
    settings = Settings.load(env={}, settings_file=settings_file)
    assert settings.seed == 7
    assert settings.rrf_k == 30


def test_overrides_win_over_everything(tmp_path) -> None:
    settings_file = tmp_path / "settings.yaml"
    settings_file.write_text("seed: 7\n", encoding="utf-8")
    settings = Settings.load(
        env={"RAG_SEED": "11"}, settings_file=settings_file, overrides={"seed": 99}
    )
    assert settings.seed == 99


def test_invalid_choices_and_booleans_are_rejected() -> None:
    with pytest.raises(ValueError, match="RAG_LLM_PROVIDER"):
        Settings.load(env={"RAG_LLM_PROVIDER": "telepathy"}, settings_file=None)
    with pytest.raises(ValueError, match="RERANK_ENABLED"):
        Settings.load(env={"RERANK_ENABLED": "maybe"}, settings_file=None)
    with pytest.raises(ValueError, match="RAG_SEED"):
        Settings.load(env={"RAG_SEED": "not-a-number"}, settings_file=None)


def test_validate_rejects_impossible_combinations() -> None:
    base = Settings.load(env={}, settings_file=None)
    with pytest.raises(ValueError, match="top_k_dense"):
        config_module.replace(base, top_k_dense=0).validate()
    with pytest.raises(ValueError, match="chunk_overlap_tokens"):
        config_module.replace(base, chunk_size_tokens=100, chunk_overlap_tokens=100).validate()


def test_cache_key_excludes_paths() -> None:
    base = Settings.load(env={}, settings_file=None)
    other = config_module.replace(base, output_dir=base.output_dir / "elsewhere")
    assert base.as_cache_key() == other.as_cache_key()
    changed = config_module.replace(base, rrf_k=1)
    assert base.as_cache_key() != changed.as_cache_key()


def test_get_settings_is_cached() -> None:
    reset_settings_cache()
    assert config_module.get_settings() is config_module.get_settings()
    reset_settings_cache()


def test_scored_chunk_from_chunk_and_rerank() -> None:
    doc = _document()
    chunk = _chunk(doc, 0, 5)
    scored = ScoredChunk.from_chunk(chunk, score=0.5, rank=1, stage="dense")
    assert scored.chunk_id == chunk.chunk_id
    assert (scored.char_start, scored.char_end) == chunk.span
    reranked = scored.with_rank(score=0.9, rank=2, stage="reranked")
    assert reranked.stage == "reranked"
    assert reranked.rank == 2
    assert reranked.score == 0.9
    assert scored.stage == "dense"
