"""Embedding backends."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Sequence
from typing import Protocol, cast, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from common.lexicon import content_tokens
from common.text import WORD_RE

__all__ = [
    "EmbeddingProvider",
    "HashingEmbedder",
    "OpenAIEmbedder",
    "SentenceTransformerEmbedder",
    "get_embedder",
]

FloatMatrix = NDArray[np.float32]
FloatVector = NDArray[np.float32]


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Anything that can map text to L2-normalised vectors."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> FloatMatrix:
        """Return an ``(len(texts), dim)`` float32 matrix of unit vectors."""
        ...


def _l2_normalise(matrix: FloatMatrix) -> FloatMatrix:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return cast(FloatMatrix, (matrix / norms).astype(np.float32, copy=False))


class HashingEmbedder:
    """Signed feature hashing over stemmed unigrams and character trigrams."""

    __slots__ = ("_dim",)

    def __init__(self, dim: int = 256) -> None:
        if dim < 8:
            raise ValueError("embedding dim must be >= 8")
        self._dim = dim

    @property
    def name(self) -> str:
        return f"hashing-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> dict[str, float]:
        features: dict[str, float] = {}
        for token in content_tokens(text, use_stemming=True):
            features[f"w:{token}"] = features.get(f"w:{token}", 0.0) + 1.0

        for raw in WORD_RE.findall(text.lower()):
            if len(raw) < 4:
                continue
            padded = f"#{raw}#"
            for i in range(len(padded) - 2):
                key = f"c:{padded[i : i + 3]}"
                features[key] = features.get(key, 0.0) + 0.35
        return features

    def _vector(self, text: str) -> FloatVector:
        vector = np.zeros(self._dim, dtype=np.float32)
        for feature, count in self._features(text).items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            bucket = value % self._dim
            sign = 1.0 if (value >> 63) & 1 else -1.0

            vector[bucket] += sign * np.float32(1.0 + np.log(count))
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector /= np.float32(norm)
        return vector

    def embed(self, texts: Sequence[str]) -> FloatMatrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        matrix = np.empty((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            matrix[row] = self._vector(text)
        return _l2_normalise(matrix)


class SentenceTransformerEmbedder:
    """Real dense embeddings; requires the ``[ml]`` extra."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "RAG_EMBEDDING_PROVIDER=sentence_transformers requires the 'ml' extra: "
                'pip install -e ".[ml]"'
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._name = model_name
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> FloatMatrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vectors = self._model.encode(
            list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


class OpenAIEmbedder:
    """Hosted embeddings; requires the ``[openai]`` extra and ``OPENAI_API_KEY``."""

    def __init__(self, model_name: str = "text-embedding-3-small") -> None:
        import os

        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "RAG_EMBEDDING_PROVIDER=openai requires the 'openai' extra: "
                'pip install -e ".[openai]"'
            ) from exc
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
        )
        self._name = model_name
        self._dim = 1536

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> FloatMatrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        response = self._client.embeddings.create(model=self._name, input=list(texts))
        matrix = np.asarray([item.embedding for item in response.data], dtype=np.float32)
        self._dim = int(matrix.shape[1])
        return _l2_normalise(matrix)


def get_embedder(provider: str, model: str, dim: int) -> EmbeddingProvider:
    """Factory honouring ``RAG_EMBEDDING_PROVIDER``."""
    if provider == "hashing":
        if model.startswith("hashing-"):
            with contextlib.suppress(IndexError, ValueError):
                dim = int(model.split("-", 1)[1])
        return HashingEmbedder(dim=dim)
    if provider == "sentence_transformers":
        return SentenceTransformerEmbedder(model)
    if provider == "openai":
        return OpenAIEmbedder(model)
    raise ValueError(f"unknown embedding provider: {provider!r}")
