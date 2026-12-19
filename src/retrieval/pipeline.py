"""End-to-end retrieval pipeline: dense → sparse → RRF → rerank."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from common.config import Settings, get_settings
from common.types import Chunk, ScoredChunk
from llm.embeddings import get_embedder
from retrieval.dense import DEFAULT_INDEX_DIR, DenseRetriever
from retrieval.diagnose import DiagnoseResult, StageResults, diagnose
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.rerank import Reranker, get_reranker
from retrieval.sparse import BM25Retriever

__all__ = ["DEFAULT_INDEX_DIR", "RetrievalPipeline"]


class RetrievalPipeline:
    """The four-stage retrieval funnel with all configuration resolved up front."""

    __slots__ = ("_dense", "_index_dir", "_reranker", "_settings", "_sparse")

    def __init__(
        self,
        *,
        dense: DenseRetriever,
        sparse: BM25Retriever,
        reranker: Reranker,
        settings: Settings,
        index_dir: Path,
    ) -> None:
        self._dense = dense
        self._sparse = sparse
        self._reranker = reranker
        self._settings = settings
        self._index_dir = index_dir

    @classmethod
    def build(
        cls,
        chunks: Sequence[Chunk],
        *,
        settings: Settings | None = None,
        index_dir: Path | None = None,
    ) -> RetrievalPipeline:
        """Build both indexes and resolve the reranker for ``settings``."""
        resolved = get_settings() if settings is None else settings
        embedder = get_embedder(
            resolved.embedding_provider, resolved.embedding_model, resolved.embedding_dim
        )
        directory = DEFAULT_INDEX_DIR if index_dir is None else index_dir
        dense = DenseRetriever.build(chunks, embedder, index_dir=directory)
        sparse = BM25Retriever.build(chunks)
        reranker = get_reranker(resolved)
        return cls(
            dense=dense,
            sparse=sparse,
            reranker=reranker,
            settings=resolved,
            index_dir=directory,
        )

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def dense(self) -> DenseRetriever:
        return self._dense

    @property
    def sparse(self) -> BM25Retriever:
        return self._sparse

    @property
    def reranker(self) -> Reranker:
        return self._reranker

    @property
    def index_dir(self) -> Path:
        return self._index_dir

    def search_stages(self, query: str, *, rerank_enabled: bool | None = None) -> StageResults:
        """Run the funnel and return every stage's list (used by :func:`diagnose`)."""
        dense = tuple(self._dense.search(query, self._settings.top_k_dense))
        sparse = tuple(self._sparse.search(query, self._settings.top_k_sparse))
        fused_all = reciprocal_rank_fusion([dense, sparse], k=self._settings.rrf_k)
        fused = tuple(fused_all[: self._settings.top_k_fused])

        enabled = self._settings.rerank_enabled if rerank_enabled is None else rerank_enabled
        reranker = self._reranker
        if enabled != reranker.enabled:
            reranker = get_reranker(replace(self._settings, rerank_enabled=enabled))
        reranked = tuple(reranker.rerank(query, fused, self._settings.top_k_rerank))

        return StageResults(
            dense=dense,
            sparse=sparse,
            fused=fused,
            reranked=reranked,
            rerank_enabled=enabled,
        )

    def retrieve(self, query: str) -> list[ScoredChunk]:
        """The final reranked context list for ``query``."""
        return list(self.search_stages(query).reranked)

    def run(self, query: str, query_id: str | None = None) -> DiagnoseResult:
        """Full stage-by-stage diagnosis for ``query``."""
        return diagnose(
            query,
            query_id=query_id,
            pipeline=self,
            settings=self._settings,
        )
