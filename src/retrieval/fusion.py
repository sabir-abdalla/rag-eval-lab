"""Reciprocal Rank Fusion (RRF) — the hybrid-retrieval combiner."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from common.types import ScoredChunk

__all__ = ["DEFAULT_RRF_K", "reciprocal_rank_fusion"]

DEFAULT_RRF_K: Final[int] = 60


def reciprocal_rank_fusion(
    result_sets: Sequence[Sequence[ScoredChunk]], *, k: int = DEFAULT_RRF_K
) -> list[ScoredChunk]:
    """Merge ranked result lists into one ``stage="fused"`` list."""
    if k < 1:
        raise ValueError(f"RRF k must be >= 1, got {k}")

    scores: dict[str, float] = {}
    representative: dict[str, ScoredChunk] = {}
    sources: dict[str, set[str]] = {}

    for results in result_sets:
        seen_in_set: set[str] = set()
        for position, result in enumerate(results, start=1):
            chunk_id = result.chunk_id
            if chunk_id in seen_in_set:
                continue
            seen_in_set.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + position)
            representative.setdefault(chunk_id, result)
            sources.setdefault(chunk_id, set()).add(result.stage)

    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    fused: list[ScoredChunk] = []
    for rank, chunk_id in enumerate(ordered, start=1):
        first = representative[chunk_id]
        metadata = dict(first.metadata)
        metadata["sources"] = ",".join(sorted(sources[chunk_id]))
        fused.append(
            ScoredChunk(
                chunk_id=first.chunk_id,
                doc_id=first.doc_id,
                text=first.text,
                score=scores[chunk_id],
                rank=rank,
                stage="fused",
                char_start=first.char_start,
                char_end=first.char_end,
                metadata=metadata,
            )
        )
    return fused
