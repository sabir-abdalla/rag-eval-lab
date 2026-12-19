"""Tests for evidence-anchor resolution (`src/common/anchors.py`)."""

from __future__ import annotations

import pytest

from common.anchors import (
    MIN_OVERLAP,
    AnchorAmbiguousError,
    AnchorNotFoundError,
    group_chunks_by_doc,
    locate_anchor,
    resolve_golden,
    resolve_question,
)
from common.types import (
    Chunk,
    Evidence,
    GoldenQuestion,
    QueryType,
    Strategy,
    make_chunk_id,
    make_doc_id,
    sha256_text,
)

DOC_ID = make_doc_id("docs/a.md")
DOC_TEXT = (
    "FastAPI raises RequestValidationError when a request contains invalid data. "
    "The handler can be overridden with app.exception_handler. "
    "Basic auth returns HTTP 401 Unauthorized when the header is missing."
)
ANCHOR = "RequestValidationError when a request contains invalid data"


def _chunk(start: int, end: int, ordinal: int) -> Chunk:
    body = DOC_TEXT[start:end]
    return Chunk(
        chunk_id=make_chunk_id(Strategy.FIXED, DOC_ID, ordinal),
        doc_id=DOC_ID,
        strategy=Strategy.FIXED,
        ordinal=ordinal,
        text=body,
        char_start=start,
        char_end=end,
        char_count=len(body),
        token_count=3,
        content_sha256=sha256_text(body),
    )


def _question(*anchors: str, query_type: QueryType = QueryType.LOOKUP) -> GoldenQuestion:
    chosen = anchors or (ANCHOR,)
    evidence = tuple(Evidence(doc_id=DOC_ID, anchor_text=a) for a in chosen)
    return GoldenQuestion(
        qid="q001",
        question="A question that is long enough?",
        query_type=QueryType.SYNTHESIS if len(chosen) > 1 else query_type,
        reference_answer="ref",
        is_answerable=True,
        evidence=evidence,
    )


def test_locate_anchor_finds_unique_occurrence() -> None:
    location = locate_anchor(DOC_ID, DOC_TEXT, ANCHOR)
    assert DOC_TEXT[location.start : location.end] == ANCHOR
    assert location.length == len(ANCHOR)
    assert location.doc_id == DOC_ID


def test_locate_anchor_missing_raises() -> None:
    with pytest.raises(AnchorNotFoundError, match="not found verbatim"):
        locate_anchor(DOC_ID, DOC_TEXT, "this text is definitely not in the document")


def test_locate_anchor_empty_raises() -> None:
    with pytest.raises(AnchorNotFoundError, match="empty anchor_text"):
        locate_anchor(DOC_ID, DOC_TEXT, "")


def test_locate_anchor_ambiguous_without_char_start() -> None:
    repeated = "the same phrase appears twice here. and the same phrase appears twice here again."
    with pytest.raises(AnchorAmbiguousError, match="occurs 2 times"):
        locate_anchor(DOC_ID, repeated, "the same phrase appears twice here")


def test_locate_anchor_char_start_disambiguates() -> None:
    repeated = "the same phrase appears twice here. and the same phrase appears twice here again."
    anchor = "the same phrase appears twice here"
    first = repeated.find(anchor)
    second = repeated.find(anchor, first + 1)
    assert locate_anchor(DOC_ID, repeated, anchor, char_start=second).start == second
    assert locate_anchor(DOC_ID, repeated, anchor, char_start=first).start == first


def test_locate_anchor_rejects_wrong_char_start() -> None:
    repeated = "the same phrase appears twice here. and the same phrase appears twice here again."
    with pytest.raises(AnchorAmbiguousError, match="does not match any"):
        locate_anchor(DOC_ID, repeated, "the same phrase appears twice here", char_start=5)


def test_chunk_fully_containing_anchor_covers_and_is_relevant() -> None:
    location = locate_anchor(DOC_ID, DOC_TEXT, ANCHOR)
    chunk = _chunk(0, len(DOC_TEXT), 0)
    resolution = resolve_question(_question(), {DOC_ID: DOC_TEXT}, {DOC_ID: [chunk]})
    anchor = resolution.anchors[0]
    assert anchor.is_covered
    assert resolution.all_covered
    assert not resolution.spans_multiple_chunks
    assert resolution.expected_chunk_ids == (chunk.chunk_id,)
    assert anchor.anchor.start == location.start


def test_partial_overlap_is_relevant_but_not_covering() -> None:
    location = locate_anchor(DOC_ID, DOC_TEXT, ANCHOR)
    split = location.start + int(location.length * 0.4)
    chunk = _chunk(split, len(DOC_TEXT), 0)
    resolution = resolve_question(_question(), {DOC_ID: DOC_TEXT}, {DOC_ID: [chunk]})
    assert resolution.anchors[0].is_covered is False
    assert resolution.all_covered is False
    assert resolution.relevant_chunk_ids == (chunk.chunk_id,)
    assert resolution.expected_chunk_ids == ()


def test_tiny_overlap_is_neither_covering_nor_relevant() -> None:
    location = locate_anchor(DOC_ID, DOC_TEXT, ANCHOR)

    chunk = _chunk(location.end - 3, len(DOC_TEXT), 0)
    resolution = resolve_question(_question(), {DOC_ID: DOC_TEXT}, {DOC_ID: [chunk]})
    assert resolution.anchors[0].is_covered is False
    assert resolution.relevant_chunk_ids == ()


def test_min_overlap_threshold_value_is_frozen() -> None:
    assert MIN_OVERLAP == 0.5


def test_anchor_split_across_two_chunks_is_detected() -> None:
    location = locate_anchor(DOC_ID, DOC_TEXT, ANCHOR)
    split = location.start + location.length // 2
    first = _chunk(0, split, 0)
    second = _chunk(split, len(DOC_TEXT), 1)
    resolution = resolve_question(_question(), {DOC_ID: DOC_TEXT}, {DOC_ID: [first, second]})

    assert resolution.all_covered is False
    assert resolution.expected_chunk_ids == ()
    relevant = set(resolution.relevant_chunk_ids)
    assert relevant <= {first.chunk_id, second.chunk_id}
    assert relevant, "a mid-anchor split must leave at least one chunk relevant"


def test_overlap_at_exactly_half_counts_as_relevant() -> None:
    anchor = "x" * 40
    text = "pad " + anchor + " tail"
    location = locate_anchor(DOC_ID, text, anchor)
    start = location.start + 20
    chunk = Chunk(
        chunk_id=make_chunk_id(Strategy.FIXED, DOC_ID, 0),
        doc_id=DOC_ID,
        strategy=Strategy.FIXED,
        ordinal=0,
        text=text[start:],
        char_start=start,
        char_end=len(text),
        char_count=len(text[start:]),
        token_count=3,
        content_sha256=sha256_text(text[start:]),
    )
    question = GoldenQuestion(
        qid="q003",
        question="Is half an overlap enough?",
        query_type=QueryType.LOOKUP,
        reference_answer="ref",
        is_answerable=True,
        evidence=(Evidence(doc_id=DOC_ID, anchor_text=anchor),),
    )
    resolution = resolve_question(question, {DOC_ID: text}, {DOC_ID: [chunk]})
    assert resolution.relevant_chunk_ids == (chunk.chunk_id,)
    assert resolution.all_covered is False


def test_multiple_covering_chunks_marks_spanning() -> None:
    location = locate_anchor(DOC_ID, DOC_TEXT, ANCHOR)
    overlapping = _chunk(max(0, location.start - 5), len(DOC_TEXT), 0)
    wide = _chunk(0, len(DOC_TEXT), 1)
    resolution = resolve_question(_question(), {DOC_ID: DOC_TEXT}, {DOC_ID: [overlapping, wide]})
    assert resolution.all_covered
    assert len(resolution.expected_chunk_ids) == 2
    assert resolution.spans_multiple_chunks


def test_unknown_doc_id_raises() -> None:
    with pytest.raises(AnchorNotFoundError, match="unknown doc_id"):
        resolve_question(_question(), {}, {})


def test_unanswerable_question_resolves_to_nothing() -> None:
    question = GoldenQuestion(
        qid="q002",
        question="An unanswerable question?",
        query_type=QueryType.UNANSWERABLE,
        reference_answer="no",
        is_answerable=False,
    )
    resolution = resolve_question(question, {DOC_ID: DOC_TEXT}, {DOC_ID: []})
    assert resolution.is_answerable is False
    assert resolution.anchors == ()
    assert resolution.expected_chunk_ids == ()
    assert resolution.all_covered is False


def test_expected_doc_ids_are_sorted_and_unique() -> None:
    chunk = _chunk(0, len(DOC_TEXT), 0)
    resolution = resolve_question(_question(), {DOC_ID: DOC_TEXT}, {DOC_ID: [chunk]})
    assert resolution.expected_doc_ids == (DOC_ID,)


def test_group_chunks_by_doc_sorts_by_ordinal() -> None:
    second = _chunk(10, 40, 1)
    first = _chunk(0, 10, 0)
    grouped = group_chunks_by_doc([second, first])
    assert [chunk.ordinal for chunk in grouped[DOC_ID]] == [0, 1]


def test_resolve_golden_keys_by_qid() -> None:
    chunk = _chunk(0, len(DOC_TEXT), 0)
    questions = [_question(), _question()]
    questions[1] = questions[1].model_copy(update={"qid": "q002"})
    resolved = resolve_golden(questions, {DOC_ID: DOC_TEXT}, [chunk])
    assert set(resolved) == {"q001", "q002"}
    assert all(r.expected_chunk_ids == (chunk.chunk_id,) for r in resolved.values())
