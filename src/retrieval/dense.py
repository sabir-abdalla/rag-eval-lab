"""Dense retrieval: exact cosine similarity over an in-memory float32 matrix."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from common.config import REPO_ROOT
from common.io import canonical_hash, ensure_dir, read_json, read_jsonl, write_json, write_jsonl
from common.types import Chunk, ScoredChunk
from llm.embeddings import EmbeddingProvider

__all__ = ["DEFAULT_INDEX_DIR", "DenseRetriever"]

FloatMatrix = NDArray[np.float32]
FloatVector = NDArray[np.float32]

DEFAULT_INDEX_DIR: Final[Path] = REPO_ROOT / "data" / "index"

_SCHEMA_VERSION: Final[str] = "1.0"
_MANIFEST_FILE: Final[str] = "dense_manifest.json"
_MATRIX_FILE: Final[str] = "dense_matrix.npy"
_CHUNKS_FILE: Final[str] = "dense_chunks.jsonl"


def _chunk_sort_key(chunk: Chunk) -> str:
    """Corpus order for the index: by ``chunk_id``, independent of input order."""
    return chunk.chunk_id


def _reject_duplicate_chunk_ids(chunks: Sequence[Chunk]) -> None:
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen:
            raise ValueError(f"duplicate chunk_id in dense index: {chunk.chunk_id!r}")
        seen.add(chunk.chunk_id)


def _content_hash(chunks: Sequence[Chunk], embedder: EmbeddingProvider) -> str:
    """Hash the chunk-set content plus the embedder identity."""
    payload: dict[str, Any] = {
        "kind": "dense_index",
        "embedding_model": embedder.name,
        "embedding_dim": embedder.dim,
        "chunks": [
            [chunk.chunk_id, chunk.content_sha256, chunk.char_start, chunk.char_end]
            for chunk in chunks
        ],
    }
    return canonical_hash(payload)


def _chunk_row(chunk: Chunk) -> dict[str, Any]:
    """One JSONL row of persisted chunk metadata (text included: ScoredChunk carries it)."""
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "text": chunk.text,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "content_sha256": chunk.content_sha256,
        "metadata": {str(key): str(value) for key, value in chunk.metadata.items()},
    }


def _try_load_cache(
    directory: Path, chunks: Sequence[Chunk], embedder: EmbeddingProvider, content_hash: str
) -> FloatMatrix | None:
    """Return the cached matrix iff every guard matches, else ``None``."""
    manifest_path = directory / _MANIFEST_FILE
    matrix_path = directory / _MATRIX_FILE
    rows_path = directory / _CHUNKS_FILE
    if not (manifest_path.is_file() and matrix_path.is_file() and rows_path.is_file()):
        return None
    try:
        manifest = read_json(manifest_path)
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    if manifest.get("content_hash") != content_hash:
        return None
    try:
        matrix = cast(FloatMatrix, np.load(matrix_path, allow_pickle=False))
    except (OSError, ValueError):
        return None
    if matrix.dtype != np.float32 or matrix.shape != (len(chunks), embedder.dim):
        return None
    try:
        rows = read_jsonl(rows_path)
    except (OSError, ValueError):
        return None
    if [row.get("chunk_id") for row in rows] != [chunk.chunk_id for chunk in chunks]:
        return None
    if [row.get("content_sha256") for row in rows] != [chunk.content_sha256 for chunk in chunks]:
        return None
    return np.ascontiguousarray(matrix, dtype=np.float32)


class DenseRetriever:
    """Exact-cosine dense retriever over a prebuilt float32 matrix."""

    __slots__ = ("_chunks", "_content_hash", "_embedder", "_loaded_from_cache", "_matrix")

    def __init__(
        self,
        *,
        chunks: Sequence[Chunk],
        matrix: FloatMatrix,
        embedder: EmbeddingProvider,
        content_hash: str,
        loaded_from_cache: bool,
    ) -> None:
        self._chunks: tuple[Chunk, ...] = tuple(chunks)
        self._matrix = matrix
        self._embedder = embedder
        self._content_hash = content_hash
        self._loaded_from_cache = loaded_from_cache

    @classmethod
    def build(
        cls,
        chunks: Sequence[Chunk],
        embedder: EmbeddingProvider,
        *,
        index_dir: Path | None = None,
        persist: bool = True,
    ) -> DenseRetriever:
        """Embed ``chunks`` unless a valid cache for this exact chunk set exists."""
        ordered = tuple(sorted(chunks, key=_chunk_sort_key))
        _reject_duplicate_chunk_ids(ordered)
        content_hash = _content_hash(ordered, embedder)
        directory = DEFAULT_INDEX_DIR if index_dir is None else index_dir

        if persist:
            cached = _try_load_cache(directory, ordered, embedder, content_hash)
            if cached is not None:
                return cls(
                    chunks=ordered,
                    matrix=cached,
                    embedder=embedder,
                    content_hash=content_hash,
                    loaded_from_cache=True,
                )

        texts = [chunk.text for chunk in ordered]
        matrix = embedder.embed(texts)
        if matrix.shape != (len(ordered), embedder.dim):
            raise ValueError(
                f"embedder {embedder.name!r} returned shape {matrix.shape}, "
                f"expected {(len(ordered), embedder.dim)}"
            )
        retriever = cls(
            chunks=ordered,
            matrix=np.ascontiguousarray(matrix, dtype=np.float32),
            embedder=embedder,
            content_hash=content_hash,
            loaded_from_cache=False,
        )
        if persist:
            retriever._write_cache(directory)
        return retriever

    @property
    def size(self) -> int:
        """Number of indexed chunks."""
        return len(self._chunks)

    @property
    def dim(self) -> int:
        """Embedding dimension of the index."""
        return self._embedder.dim

    @property
    def embedding_model(self) -> str:
        return self._embedder.name

    @property
    def content_hash(self) -> str:
        """Content hash that decides whether :meth:`build` reuses the cache."""
        return self._content_hash

    @property
    def loaded_from_cache(self) -> bool:
        return self._loaded_from_cache

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self._chunks

    def __len__(self) -> int:
        return len(self._chunks)

    def search(self, query: str, k: int = 10) -> list[ScoredChunk]:
        """Top-``k`` chunks by cosine similarity, ranked 1..n with a deterministic tie-break."""
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if not self._chunks:
            return []

        query_vector = self._embed_one(query)
        scores = cast(FloatVector, self._matrix @ query_vector)

        order = sorted(
            range(len(self._chunks)),
            key=lambda row: (-float(scores[row]), self._chunks[row].chunk_id),
        )
        metadata = {"retriever": "dense", "embedding_model": self._embedder.name}
        return [
            ScoredChunk.from_chunk(
                self._chunks[row],
                score=float(scores[row]),
                rank=rank,
                stage="dense",
                metadata=metadata,
            )
            for rank, row in enumerate(order[:k], start=1)
        ]

    def _embed_one(self, query: str) -> FloatVector:
        matrix = self._embedder.embed([query])
        if matrix.shape != (1, self._embedder.dim):
            raise ValueError(
                f"embedder {self._embedder.name!r} returned shape {matrix.shape} for one query"
            )
        vector = np.asarray(matrix[0], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector = vector / np.float32(norm)
        return vector

    def _write_cache(self, directory: Path) -> None:
        ensure_dir(directory)
        np.save(directory / _MATRIX_FILE, self._matrix, allow_pickle=False)
        write_jsonl(directory / _CHUNKS_FILE, (_chunk_row(chunk) for chunk in self._chunks))
        write_json(
            directory / _MANIFEST_FILE,
            {
                "schema_version": _SCHEMA_VERSION,
                "kind": "dense_index",
                "content_hash": self._content_hash,
                "embedding_model": self._embedder.name,
                "embedding_dim": self._embedder.dim,
                "dtype": "float32",
                "n_chunks": len(self._chunks),
                "matrix_file": _MATRIX_FILE,
                "chunks_file": _CHUNKS_FILE,
            },
        )
