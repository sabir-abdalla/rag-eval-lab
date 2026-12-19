"""Token counting."""

from __future__ import annotations

import re
from functools import lru_cache

__all__ = ["TOKEN_EQUIV_CHARS", "count_tokens", "tokenize"]

TOKEN_EQUIV_CHARS = 4

_PIECE_RE = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> list[str]:
    """Split ``text`` into approximate BPE tokens."""
    tokens: list[str] = []
    for piece in _PIECE_RE.findall(text):
        if piece.isalnum() and len(piece) > TOKEN_EQUIV_CHARS:
            width = TOKEN_EQUIV_CHARS
            tokens.extend(piece[i : i + width] for i in range(0, len(piece), width))
        else:
            tokens.append(piece)
    return tokens


@lru_cache(maxsize=4096)
def count_tokens(text: str) -> int:
    """Number of approximate tokens in ``text`` (cached; deterministic)."""
    if not text.strip():
        return 0
    return len(tokenize(text))
