"""Sparse retrieval: BM25 (Okapi) over the shared content-token definition."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi

from common.lexicon import content_tokens
from common.types import Chunk, ScoredChunk

__all__ = ["BM25_B", "BM25_K1", "BM25Retriever"]

BM25_K1: Final[float] = 1.5
BM25_B: Final[float] = 0.75


def _chunk_sort_key(chunk: Chunk) -> str:
    return chunk.chunk_id


class BM25Retriever:
    """Deterministic BM25 Okapi retriever over an in-memory chunk list."""

    __slots__ = ("_bm25", "_chunks", "_tokenised")

    def __init__(
        self, *, chunks: Sequence[Chunk], bm25: Any, tokenised: Sequence[Sequence[str]]
    ) -> None:
        self._chunks: tuple[Chunk, ...] = tuple(chunks)
        self._bm25 = bm25
        self._tokenised: tuple[tuple[str, ...], ...] = tuple(tuple(tokens) for tokens in tokenised)

    @classmethod
    def build(cls, chunks: Sequence[Chunk]) -> BM25Retriever:
        """Tokenise every chunk once and fit the BM25 model."""
        ordered = tuple(sorted(chunks, key=_chunk_sort_key))
        seen: set[str] = set()
        for chunk in ordered:
            if chunk.chunk_id in seen:
                raise ValueError(f"duplicate chunk_id in BM25 index: {chunk.chunk_id!r}")
            seen.add(chunk.chunk_id)

        tokenised = tuple(tuple(content_tokens(chunk.text)) for chunk in ordered)
        total_tokens = sum(len(tokens) for tokens in tokenised)
        bm25: Any = None
        if total_tokens > 0:
            bm25 = BM25Okapi([list(tokens) for tokens in tokenised], k1=BM25_K1, b=BM25_B)
        return cls(chunks=ordered, bm25=bm25, tokenised=tokenised)

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self._chunks

    def __len__(self) -> int:
        return len(self._chunks)

    def search(self, query: str, k: int = 10) -> list[ScoredChunk]:
        """Top-``k`` chunks by BM25 score, ranked 1..n with a deterministic tie-break."""
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if not self._chunks or self._bm25 is None:
            return []

        scores = self._scores(query)
        order = sorted(
            range(len(self._chunks)),
            key=lambda row: (-float(scores[row]), self._chunks[row].chunk_id),
        )
        metadata = {"retriever": "sparse", "bm25": "okapi"}
        return [
            ScoredChunk.from_chunk(
                self._chunks[row],
                score=float(scores[row]),
                rank=rank,
                stage="sparse",
                metadata=metadata,
            )
            for rank, row in enumerate(order[:k], start=1)
        ]

    def _scores(self, query: str) -> NDArray[np.float64]:
        tokens = content_tokens(query)
        raw = self._bm25.get_scores(tokens)
        scores = np.asarray(raw, dtype=np.float64).reshape(-1)
        if scores.shape[0] != len(self._chunks):
            raise ValueError(
                f"BM25 produced {scores.shape[0]} scores for {len(self._chunks)} chunks"
            )
        return scores
