"""Evidence-anchor resolution."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from common.types import Chunk, GoldenQuestion

__all__ = [
    "MIN_OVERLAP",
    "AnchorAmbiguousError",
    "AnchorLocation",
    "AnchorNotFoundError",
    "AnchorResolution",
    "locate_anchor",
    "resolve_golden",
    "resolve_question",
]

MIN_OVERLAP = 0.5


class AnchorNotFoundError(LookupError):
    """The anchor text does not occur in the document."""


class AnchorAmbiguousError(LookupError):
    """The anchor text occurs more than once and no usable ``char_start`` disambiguates it."""


@dataclass(frozen=True, slots=True)
class AnchorLocation:
    """A located evidence span."""

    doc_id: str
    start: int
    end: int
    anchor_text: str

    @property
    def length(self) -> int:
        return self.end - self.start


def locate_anchor(
    doc_id: str,
    doc_text: str,
    anchor_text: str,
    *,
    char_start: int | None = None,
) -> AnchorLocation:
    """Locate ``anchor_text`` in ``doc_text``."""
    if not anchor_text:
        raise AnchorNotFoundError(f"{doc_id}: empty anchor_text")

    occurrences: list[int] = []
    cursor = 0
    while True:
        found = doc_text.find(anchor_text, cursor)
        if found < 0:
            break
        occurrences.append(found)
        cursor = found + 1

    if not occurrences:
        raise AnchorNotFoundError(f"{doc_id}: anchor_text not found verbatim: {anchor_text[:80]!r}")

    if char_start is not None:
        if char_start not in occurrences:
            raise AnchorAmbiguousError(
                f"{doc_id}: char_start={char_start} does not match any of the "
                f"{len(occurrences)} occurrence(s) {occurrences[:5]}"
            )
        chosen = char_start
    elif len(occurrences) == 1:
        chosen = occurrences[0]
    else:
        raise AnchorAmbiguousError(
            f"{doc_id}: anchor_text occurs {len(occurrences)} times "
            f"({occurrences[:5]}); set char_start to disambiguate"
        )

    return AnchorLocation(
        doc_id=doc_id,
        start=chosen,
        end=chosen + len(anchor_text),
        anchor_text=anchor_text,
    )


def _overlap_fraction(chunk: Chunk, location: AnchorLocation) -> float:
    overlap = min(chunk.char_end, location.end) - max(chunk.char_start, location.start)
    if overlap <= 0:
        return 0.0
    return overlap / max(1, location.length)


@dataclass(frozen=True, slots=True)
class AnchorResolution:
    """What one evidence anchor resolves to, over one chunk set."""

    anchor: AnchorLocation
    covering_chunk_ids: tuple[str, ...]
    relevant_chunk_ids: tuple[str, ...]

    @property
    def is_covered(self) -> bool:
        return bool(self.covering_chunk_ids)


@dataclass(frozen=True, slots=True)
class QuestionResolution:
    """What one golden question resolves to, over one chunk set."""

    qid: str
    is_answerable: bool
    anchors: tuple[AnchorResolution, ...]

    @property
    def expected_chunk_ids(self) -> tuple[str, ...]:
        """Every chunk that covers at least one anchor, sorted for determinism."""
        ids: set[str] = set()
        for anchor in self.anchors:
            ids.update(anchor.covering_chunk_ids)
        return tuple(sorted(ids))

    @property
    def relevant_chunk_ids(self) -> tuple[str, ...]:
        ids: set[str] = set()
        for anchor in self.anchors:
            ids.update(anchor.relevant_chunk_ids)
        return tuple(sorted(ids))

    @property
    def expected_doc_ids(self) -> tuple[str, ...]:
        return tuple(sorted({anchor.anchor.doc_id for anchor in self.anchors}))

    @property
    def all_covered(self) -> bool:
        return bool(self.anchors) and all(anchor.is_covered for anchor in self.anchors)

    @property
    def spans_multiple_chunks(self) -> bool:
        """True when any anchor can only be covered by more than one chunk."""
        return any(len(anchor.covering_chunk_ids) > 1 for anchor in self.anchors)


def resolve_question(
    question: GoldenQuestion,
    documents: Mapping[str, str],
    chunks_by_doc: Mapping[str, Sequence[Chunk]],
) -> QuestionResolution:
    """Resolve every anchor of ``question`` against one chunk set."""
    if not question.is_answerable:
        return QuestionResolution(qid=question.qid, is_answerable=False, anchors=())

    resolutions: list[AnchorResolution] = []
    for evidence in question.evidence:
        doc_text = documents.get(evidence.doc_id)
        if doc_text is None:
            raise AnchorNotFoundError(f"{question.qid}: unknown doc_id {evidence.doc_id}")
        location = locate_anchor(
            evidence.doc_id,
            doc_text,
            evidence.anchor_text,
            char_start=evidence.char_start,
        )
        doc_chunks = chunks_by_doc.get(evidence.doc_id, ())
        covering = tuple(
            sorted(
                chunk.chunk_id for chunk in doc_chunks if chunk.covers(location.start, location.end)
            )
        )
        relevant = tuple(
            sorted(
                chunk.chunk_id
                for chunk in doc_chunks
                if _overlap_fraction(chunk, location) >= MIN_OVERLAP
            )
        )
        resolutions.append(
            AnchorResolution(
                anchor=location, covering_chunk_ids=covering, relevant_chunk_ids=relevant
            )
        )

    return QuestionResolution(qid=question.qid, is_answerable=True, anchors=tuple(resolutions))


def group_chunks_by_doc(chunks: Iterable[Chunk]) -> dict[str, list[Chunk]]:
    """Group chunks by ``doc_id``, each list ordered by ``ordinal``."""
    grouped: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.doc_id, []).append(chunk)
    for items in grouped.values():
        items.sort(key=lambda chunk: chunk.ordinal)
    return grouped


def resolve_golden(
    questions: Iterable[GoldenQuestion],
    documents: Mapping[str, str],
    chunks: Sequence[Chunk],
) -> dict[str, QuestionResolution]:
    """Resolve a whole golden set against one chunk set, keyed by ``qid``."""
    by_doc = group_chunks_by_doc(chunks)
    return {question.qid: resolve_question(question, documents, by_doc) for question in questions}
