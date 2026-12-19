"""Reranking — the second retrieval stage."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any, Final, Protocol

import numpy as np

from common.config import Settings, get_settings
from common.lexicon import content_tokens, is_stopword, stem
from common.text import WORD_RE
from common.types import ScoredChunk

__all__ = [
    "DEFAULT_BGE_MODEL",
    "DEFAULT_LEXICAL_MODEL",
    "BGEReranker",
    "LexicalCrossEncoderReranker",
    "Reranker",
    "get_reranker",
]

DEFAULT_LEXICAL_MODEL: Final[str] = "lexical-overlap-v1"
DEFAULT_BGE_MODEL: Final[str] = "BAAI/bge-reranker-base"


WEIGHT_COVERAGE: Final[float] = 0.55
WEIGHT_PHRASE: Final[float] = 0.15
WEIGHT_IDENTIFIER: Final[float] = 0.15
WEIGHT_PROXIMITY: Final[float] = 0.15


PROXIMITY_WINDOW: Final[float] = 8.0


class Reranker(Protocol):
    """A reranker is a joint ``(query, chunk)`` scorer with an ablation switch."""

    @property
    def name(self) -> str:
        """Model identifier reported in ``metadata["reranker"]``."""
        ...

    @property
    def enabled(self) -> bool:
        """``False`` when ``RERANK_ENABLED=false`` (pass-through mode)."""
        ...

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], k: int) -> list[ScoredChunk]:
        """Return at most ``k`` chunks, ranked 1..n, ``stage="reranked"``."""
        ...


def _validate_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def _document_tokens(text: str) -> list[str]:
    """Raw word tokens, case preserved (identifiers must stay exact)."""
    return WORD_RE.findall(text)


def _normalised_phrase(text: str) -> str:
    """Whitespace-collapsed, case-folded text for whole-phrase containment tests."""
    return " ".join(text.casefold().split())


def _coverage(query_tokens: frozenset[str], text: str) -> float:
    """Fraction of distinct query content terms present in the chunk."""
    if not query_tokens:
        return 0.0
    document = frozenset(content_tokens(text))
    return len(query_tokens & document) / len(query_tokens)


def _phrase_score(query: str, text: str) -> float:
    """Whole-query phrase hit (1.0) or the fraction of query bigrams that appear."""
    query_phrase = _normalised_phrase(query)
    if not query_phrase:
        return 0.0
    if query_phrase in _normalised_phrase(text):
        return 1.0
    query_tokens = [token.casefold() for token in _document_tokens(query)]
    if len(query_tokens) < 2:
        return 0.0
    document_tokens = [token.casefold() for token in _document_tokens(text)]
    document_bigrams = set(pairwise(document_tokens))
    bigrams = list(pairwise(query_tokens))
    matched = sum(1 for bigram in bigrams if bigram in document_bigrams)
    return matched / len(bigrams)


def _is_identifier(token: str) -> bool:
    """API names, error classes, snake_case/dotted identifiers, status codes and numbers."""
    if "_" in token or "." in token:
        return True
    if any(character.isdigit() for character in token):
        return True
    if token.isupper() and len(token) >= 2:
        return True
    return any(character.isupper() for character in token) and any(
        character.islower() for character in token
    )


def _identifier_terms(query: str) -> tuple[str, ...]:
    """Distinct identifier-shaped tokens of the query, in first-occurrence order."""
    seen: set[str] = set()
    terms: list[str] = []
    for token in _document_tokens(query):
        if token in seen or not _is_identifier(token):
            continue
        seen.add(token)
        terms.append(token)
    return tuple(terms)


def _identifier_score(terms: Sequence[str], text: str) -> float:
    """Fraction of query identifiers present in the chunk as exact tokens."""
    if not terms:
        return 0.0
    document_tokens = set(_document_tokens(text))
    return sum(1 for term in terms if term in document_tokens) / len(terms)


def _proximity_score(query: str, text: str) -> float:
    """Closeness of the nearest two distinct query terms inside the chunk."""
    query_terms = tuple(dict.fromkeys(content_tokens(query)))
    if len(query_terms) < 2:
        return 0.0
    positions: dict[str, list[int]] = {}
    for index, raw_token in enumerate(_document_tokens(text)):
        if is_stopword(raw_token.casefold()):
            continue
        term = stem(raw_token.casefold())
        positions.setdefault(term, []).append(index)

    events: list[tuple[int, str]] = []
    for term in query_terms:
        for position in positions.get(term, ()):
            events.append((position, term))
    if len(events) < 2:
        return 0.0
    events.sort()

    minimum_gap: int | None = None
    for (left_position, left_term), (right_position, right_term) in pairwise(events):
        if left_term == right_term:
            continue
        gap = right_position - left_position
        if minimum_gap is None or gap < minimum_gap:
            minimum_gap = gap
    if minimum_gap is None:
        return 0.0
    return 1.0 / (1.0 + (minimum_gap - 1) / PROXIMITY_WINDOW)


def _reranked_chunk(
    candidate: ScoredChunk,
    *,
    score: float,
    rank: int,
    reranker: str,
    enabled: bool,
) -> ScoredChunk:
    metadata = dict(candidate.metadata)
    metadata["reranker"] = reranker
    metadata["rerank_enabled"] = "true" if enabled else "false"
    return ScoredChunk(
        chunk_id=candidate.chunk_id,
        doc_id=candidate.doc_id,
        text=candidate.text,
        score=score,
        rank=rank,
        stage="reranked",
        char_start=candidate.char_start,
        char_end=candidate.char_end,
        metadata=metadata,
    )


def _passthrough(candidates: Sequence[ScoredChunk], k: int) -> list[ScoredChunk]:
    """Ablation mode: keep the fused order and scores, only re-stamp the stage."""
    _validate_k(k)
    return [
        _reranked_chunk(candidate, score=candidate.score, rank=rank, reranker="none", enabled=False)
        for rank, candidate in enumerate(candidates[:k], start=1)
    ]


class LexicalCrossEncoderReranker:
    """Offline lexical cross-encoder stand-in (``lexical-overlap-v1``)."""

    __slots__ = ("_enabled", "_model")

    def __init__(self, *, model: str = DEFAULT_LEXICAL_MODEL, enabled: bool = True) -> None:
        self._model = model
        self._enabled = enabled

    @property
    def name(self) -> str:
        return self._model

    @property
    def enabled(self) -> bool:
        return self._enabled

    def score_pair(self, query: str, text: str) -> float:
        """Joint lexical score in ``[0, 1]`` for one ``(query, chunk)`` pair."""
        query_tokens = frozenset(content_tokens(query))
        identifiers = _identifier_terms(query)
        score = (
            WEIGHT_COVERAGE * _coverage(query_tokens, text)
            + WEIGHT_PHRASE * _phrase_score(query, text)
            + WEIGHT_IDENTIFIER * _identifier_score(identifiers, text)
            + WEIGHT_PROXIMITY * _proximity_score(query, text)
        )

        return min(1.0, max(0.0, score))

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], k: int) -> list[ScoredChunk]:
        _validate_k(k)
        if not self._enabled:
            return _passthrough(candidates, k)
        scored = [(self.score_pair(query, candidate.text), candidate) for candidate in candidates]
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            _reranked_chunk(
                candidate,
                score=score,
                rank=rank,
                reranker=self._model,
                enabled=True,
            )
            for rank, (score, candidate) in enumerate(scored[:k], start=1)
        ]


class BGEReranker:
    """``BAAI/bge-reranker-base`` cross-encoder, lazily imported."""

    __slots__ = ("_device", "_enabled", "_model", "_model_instance")

    def __init__(
        self,
        *,
        model: str = DEFAULT_BGE_MODEL,
        enabled: bool = True,
        device: str = "cpu",
    ) -> None:
        self._model = model
        self._enabled = enabled
        self._device = device
        self._model_instance: Any = None

    @property
    def name(self) -> str:
        return self._model

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _cross_encoder(self) -> Any:
        if self._model_instance is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "RERANK_PROVIDER=bge requires the 'ml' extra: pip install -e \".[ml]\" "
                    "(it installs sentence-transformers and torch). The default offline "
                    "reranker is RERANK_PROVIDER=lexical."
                ) from exc
            self._model_instance = CrossEncoder(self._model, device=self._device)
        return self._model_instance

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], k: int) -> list[ScoredChunk]:
        _validate_k(k)
        if not self._enabled:
            return _passthrough(candidates, k)
        if not candidates:
            return []
        encoder = self._cross_encoder()
        pairs = [(query, candidate.text) for candidate in candidates]
        raw_scores = np.asarray(encoder.predict(pairs), dtype=np.float64).reshape(-1)
        if raw_scores.shape[0] != len(candidates):
            raise RuntimeError(
                f"cross-encoder returned {raw_scores.shape[0]} scores for {len(candidates)} pairs"
            )
        scored = list(zip([float(score) for score in raw_scores], candidates, strict=True))
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            _reranked_chunk(
                candidate,
                score=score,
                rank=rank,
                reranker=self._model,
                enabled=True,
            )
            for rank, (score, candidate) in enumerate(scored[:k], start=1)
        ]


def get_reranker(settings: Settings | None = None) -> Reranker:
    """Factory honouring ``RERANK_ENABLED`` / ``RERANK_PROVIDER`` / ``RERANK_MODEL``."""
    resolved = get_settings() if settings is None else settings

    if resolved.rerank_provider == "lexical":
        return LexicalCrossEncoderReranker(
            model=resolved.rerank_model, enabled=resolved.rerank_enabled
        )
    if resolved.rerank_provider == "bge":
        model = (
            DEFAULT_BGE_MODEL
            if resolved.rerank_model == DEFAULT_LEXICAL_MODEL
            else resolved.rerank_model
        )
        return BGEReranker(model=model, enabled=resolved.rerank_enabled)
    raise NotImplementedError(
        f"RERANK_PROVIDER={resolved.rerank_provider!r} is not implemented; supported "
        "providers are 'lexical' (default, offline) and 'bge' (requires the 'ml' extra)"
    )
