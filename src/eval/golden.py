"""Golden-dataset loading and anchor resolution."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from common.anchors import (
    AnchorAmbiguousError,
    AnchorNotFoundError,
    QuestionResolution,
    group_chunks_by_doc,
    resolve_golden,
)
from common.io import read_models
from common.types import Chunk, Document, GoldenQuestion

__all__ = [
    "DEFAULT_GOLDEN_PATH",
    "GoldenAnchorError",
    "GoldenDataset",
    "GoldenError",
    "build_golden",
    "load_golden",
    "load_golden_dataset",
    "load_golden_questions",
]

DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parents[2] / "data" / "golden" / "qa.jsonl"


class GoldenError(ValueError):
    """The golden set cannot be used as loaded (empty, duplicated, or unresolvable)."""


class GoldenAnchorError(GoldenError):
    """An anchor failed to resolve; the message names the ``qid`` to fix."""

    def __init__(self, qid: str, detail: str) -> None:
        self.qid = qid
        super().__init__(f"{qid}: cannot resolve evidence anchor: {detail}")


@dataclass(frozen=True, slots=True)
class GoldenDataset:
    """The golden questions joined to one corpus and one chunk set."""

    questions: tuple[GoldenQuestion, ...]
    documents: Mapping[str, str]
    chunks: tuple[Chunk, ...]
    chunks_by_doc: Mapping[str, tuple[Chunk, ...]]
    resolutions: Mapping[str, QuestionResolution]

    @property
    def qids(self) -> tuple[str, ...]:
        """Every ``qid`` in ascending order (``questions`` is already sorted)."""
        return tuple(question.qid for question in self.questions)

    @property
    def coverage_gaps(self) -> tuple[str, ...]:
        """Answerable ``qid``s whose evidence is not fully covered by any chunk."""
        return tuple(
            question.qid
            for question in self.questions
            if question.is_answerable and not self.resolutions[question.qid].expected_chunk_ids
        )

    def question(self, qid: str) -> GoldenQuestion:
        """The question with ``qid`` (``KeyError`` if the dataset has no such question)."""
        for candidate in self.questions:
            if candidate.qid == qid:
                return candidate
        raise KeyError(qid)

    def resolution(self, qid: str) -> QuestionResolution:
        """The resolved anchors for ``qid``."""
        try:
            return self.resolutions[qid]
        except KeyError:
            raise KeyError(f"golden dataset has no question {qid!r}") from None


def load_golden_questions(path: Path | str = DEFAULT_GOLDEN_PATH) -> tuple[GoldenQuestion, ...]:
    """Read ``qa.jsonl`` into validated questions, sorted by ``qid``."""
    questions = read_models(Path(path), GoldenQuestion)
    if not questions:
        raise GoldenError(f"{path}: golden set is empty")
    seen: set[str] = set()
    for question in questions:
        if question.qid in seen:
            raise GoldenError(f"{path}: duplicate qid {question.qid!r}")
        seen.add(question.qid)
    return tuple(sorted(questions, key=lambda question: question.qid))


def _resolve(
    questions: Sequence[GoldenQuestion],
    documents: Mapping[str, str],
    chunks: Sequence[Chunk],
) -> dict[str, QuestionResolution]:
    """Resolve every question, naming the ``qid`` when an anchor cannot be located."""
    resolved: dict[str, QuestionResolution] = {}
    for question in questions:
        try:
            resolved[question.qid] = resolve_golden([question], documents, chunks)[question.qid]
        except (AnchorNotFoundError, AnchorAmbiguousError) as exc:
            raise GoldenAnchorError(question.qid, str(exc)) from exc
    return resolved


def build_golden(
    questions: Iterable[GoldenQuestion],
    *,
    documents: Mapping[str, str],
    chunks: Sequence[Chunk],
) -> GoldenDataset:
    """Join ``questions`` to ``documents``/``chunks`` and resolve every anchor."""
    ordered_questions = tuple(sorted(questions, key=lambda question: question.qid))
    if not ordered_questions:
        raise GoldenError("golden set is empty")
    seen: set[str] = set()
    for question in ordered_questions:
        if question.qid in seen:
            raise GoldenError(f"duplicate qid {question.qid!r}")
        seen.add(question.qid)

    ordered_chunks = tuple(sorted(chunks, key=lambda chunk: chunk.chunk_id))
    by_doc = group_chunks_by_doc(ordered_chunks)
    resolutions = _resolve(ordered_questions, documents, ordered_chunks)
    return GoldenDataset(
        questions=ordered_questions,
        documents=dict(documents),
        chunks=ordered_chunks,
        chunks_by_doc={doc_id: tuple(items) for doc_id, items in by_doc.items()},
        resolutions=resolutions,
    )


def load_golden(
    path: Path | str = DEFAULT_GOLDEN_PATH,
    *,
    documents: Mapping[str, str],
    chunks: Sequence[Chunk],
) -> GoldenDataset:
    """Load ``qa.jsonl`` and resolve it against ``documents``/``chunks``."""
    return build_golden(load_golden_questions(path), documents=documents, chunks=chunks)


def load_golden_dataset(
    *,
    golden_path: Path | str = DEFAULT_GOLDEN_PATH,
    documents_path: Path | str,
    chunks_path: Path | str,
) -> GoldenDataset:
    """Load the golden set, the normalised documents and one chunk file from disk."""
    documents = {
        document.doc_id: document.text for document in read_models(Path(documents_path), Document)
    }
    chunks = read_models(Path(chunks_path), Chunk)
    return load_golden(golden_path, documents=documents, chunks=chunks)
