"""Frozen data types shared by every module."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Strategy(str, Enum):
    """Chunking strategies."""

    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


class QueryType(str, Enum):
    """Golden-dataset question classes."""

    LOOKUP = "lookup"
    SYNTHESIS = "synthesis"
    EXACT_TERM = "exact_term"
    UNANSWERABLE = "unanswerable"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


StageName = Literal["dense", "sparse", "fused", "reranked"]

MetricName = Literal[
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]

METRIC_NAMES: tuple[MetricName, ...] = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)

FailureReason = Literal[
    "success",
    "retrieval_miss",
    "dense_miss",
    "sparse_miss",
    "fusion_lost",
    "reranker_filtered",
    "not_applicable",
    "no_evidence_defined",
]

FirstFailureStage = Literal["dense", "sparse", "dense+sparse", "fusion", "rerank"]


def sha256_text(text: str) -> str:
    """Hex sha256 of the UTF-8 encoding of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_doc_id(source_path: str) -> str:
    """``doc_<12 hex>`` derived from the corpus-relative path."""
    digest = hashlib.sha256(source_path.encode("utf-8")).hexdigest()
    return f"doc_{digest[:12]}"


def make_chunk_id(strategy: Strategy | str, doc_id: str, ordinal: int) -> str:
    """``<strategy>/<doc_id>/<ordinal:04d>``."""
    name = strategy.value if isinstance(strategy, Strategy) else strategy
    return f"{name}/{doc_id}/{ordinal:04d}"


class Document(BaseModel):
    """A normalised corpus document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(pattern=r"^doc_[0-9a-f]{12}$")
    source_path: str
    title: str
    text: str
    char_count: int = Field(ge=1)
    token_count: int = Field(ge=1)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metadata: Mapping[str, object] = Field(default_factory=dict)

    @field_validator("source_path")
    @classmethod
    def _posix_path(cls, value: str) -> str:
        if "\\" in value:
            raise ValueError("source_path must use POSIX separators")
        if value.startswith("/") or ".." in value.split("/"):
            raise ValueError("source_path must be corpus-relative and must not escape it")
        return value

    @model_validator(mode="after")
    def _invariants(self) -> Document:
        if self.char_count != len(self.text):
            raise ValueError(
                f"char_count {self.char_count} != len(text) {len(self.text)} for {self.doc_id}"
            )
        if self.content_sha256 != sha256_text(self.text):
            raise ValueError(f"content_sha256 mismatch for {self.doc_id}")
        if make_doc_id(self.source_path) != self.doc_id:
            raise ValueError(f"doc_id does not match source_path for {self.doc_id}")
        if not self.text.strip():
            raise ValueError(f"empty text for {self.doc_id}")
        return self


class Chunk(BaseModel):
    """A retrievable slice of a document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    doc_id: str = Field(pattern=r"^doc_[0-9a-f]{12}$")
    strategy: Strategy
    ordinal: int = Field(ge=0)
    text: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    char_count: int = Field(ge=1)
    token_count: int = Field(ge=1)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metadata: Mapping[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _invariants(self) -> Chunk:
        if self.char_end <= self.char_start:
            raise ValueError(f"non-positive span for {self.chunk_id}")
        if self.char_count != len(self.text):
            raise ValueError(f"char_count != len(text) for {self.chunk_id}")
        if self.content_sha256 != sha256_text(self.text):
            raise ValueError(f"content_sha256 mismatch for {self.chunk_id}")
        expected = make_chunk_id(self.strategy, self.doc_id, self.ordinal)
        if self.chunk_id != expected:
            raise ValueError(f"chunk_id {self.chunk_id!r} != expected {expected!r}")
        return self

    @property
    def span(self) -> tuple[int, int]:
        return (self.char_start, self.char_end)

    def covers(self, start: int, end: int) -> bool:
        """True iff this chunk's span fully contains ``[start, end)``."""
        return self.char_start <= start and end <= self.char_end


class Evidence(BaseModel):
    """An anchor into a document, resolved to chunk IDs at evaluation time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(pattern=r"^doc_[0-9a-f]{12}$")
    anchor_text: str = Field(min_length=20, max_length=400)
    char_start: int | None = Field(default=None, ge=0)


class GoldenQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    qid: str = Field(pattern=r"^q\d{3}$")
    question: str = Field(min_length=3)
    query_type: QueryType
    reference_answer: str
    is_answerable: bool
    evidence: tuple[Evidence, ...] = ()
    difficulty: Difficulty | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _invariants(self) -> GoldenQuestion:
        if self.is_answerable is (self.query_type is QueryType.UNANSWERABLE):
            raise ValueError(
                f"{self.qid}: is_answerable must be False iff query_type is unanswerable"
            )
        if self.is_answerable and not self.evidence:
            raise ValueError(f"{self.qid}: answerable question requires at least one evidence")
        if not self.is_answerable and self.evidence:
            raise ValueError(f"{self.qid}: unanswerable question must not carry evidence")
        if self.query_type is QueryType.SYNTHESIS:
            docs = {e.doc_id for e in self.evidence}
            if len(docs) < 2:
                raise ValueError(f"{self.qid}: synthesis requires evidence from >= 2 documents")
        return self


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """One retrieval result at one stage."""

    chunk_id: str
    doc_id: str
    text: str
    score: float
    rank: int
    stage: StageName
    char_start: int
    char_end: int
    metadata: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_chunk(
        cls,
        chunk: Chunk,
        *,
        score: float,
        rank: int,
        stage: StageName,
        metadata: Mapping[str, str] | None = None,
    ) -> ScoredChunk:
        return cls(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            text=chunk.text,
            score=score,
            rank=rank,
            stage=stage,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            metadata=dict(metadata or {}),
        )

    def with_rank(self, *, score: float, rank: int, stage: StageName) -> ScoredChunk:
        return ScoredChunk(
            chunk_id=self.chunk_id,
            doc_id=self.doc_id,
            text=self.text,
            score=score,
            rank=rank,
            stage=stage,
            char_start=self.char_start,
            char_end=self.char_end,
            metadata=self.metadata,
        )


@dataclass(frozen=True, slots=True)
class StageHit:
    """Which expected chunks survived a stage, and at what best rank."""

    hit: bool
    rank: int | None


__all__ = [
    "METRIC_NAMES",
    "Chunk",
    "Difficulty",
    "Document",
    "Evidence",
    "FailureReason",
    "FirstFailureStage",
    "GoldenQuestion",
    "MetricName",
    "QueryType",
    "ScoredChunk",
    "StageHit",
    "StageName",
    "Strategy",
    "make_chunk_id",
    "make_doc_id",
    "sha256_text",
]
