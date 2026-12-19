"""Hybrid retrieval package."""

from __future__ import annotations

from retrieval.dense import DenseRetriever
from retrieval.diagnose import (
    DiagnoseResult,
    DiagnosticPipeline,
    EvidenceDiagnosis,
    StageResults,
    classify_failure,
    diagnose,
)
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.pipeline import RetrievalPipeline
from retrieval.rerank import (
    BGEReranker,
    LexicalCrossEncoderReranker,
    Reranker,
    get_reranker,
)
from retrieval.sparse import BM25Retriever

__all__ = [
    "BGEReranker",
    "BM25Retriever",
    "DenseRetriever",
    "DiagnoseResult",
    "DiagnosticPipeline",
    "EvidenceDiagnosis",
    "LexicalCrossEncoderReranker",
    "Reranker",
    "RetrievalPipeline",
    "StageResults",
    "classify_failure",
    "diagnose",
    "get_reranker",
    "reciprocal_rank_fusion",
]
