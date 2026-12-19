"""Shared lexical utilities: stopwords, stemming, content tokens."""

from __future__ import annotations

import re
from functools import lru_cache

__all__ = ["STOPWORDS", "content_tokens", "is_stopword", "stem", "word_tokens"]

STOPWORDS: frozenset[str] = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren't",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cannot",
        "could",
        "couldn't",
        "did",
        "didn't",
        "do",
        "does",
        "doesn't",
        "doing",
        "don't",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "hadn't",
        "has",
        "hasn't",
        "have",
        "haven't",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "however",
        "i",
        "if",
        "in",
        "into",
        "is",
        "isn't",
        "it",
        "its",
        "itself",
        "just",
        "let's",
        "me",
        "more",
        "most",
        "must",
        "mustn't",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "ought",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "shan't",
        "she",
        "should",
        "shouldn't",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "wasn't",
        "we",
        "were",
        "weren't",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "won't",
        "would",
        "wouldn't",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "also",
        "may",
        "might",
        "must",
        "shall",
        "could",
        "should",
        "would",
        "upon",
        "whether",
        "within",
        "without",
        "using",
        "use",
        "used",
        "e",
        "g",
        "ie",
        "eg",
        "etc",
        "via",
        "one",
        "two",
    ]
)

_word_re = re.compile(r"[A-Za-z][A-Za-z0-9_]*|\d+(?:\.\d+)?")


_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("ational", "ate"),
    ("izations", "ize"),
    ("ization", "ize"),
    ("iveness", "ive"),
    ("fulness", "ful"),
    ("ousness", "ous"),
    ("alities", "al"),
    ("ically", "ic"),
    ("ations", "ate"),
    ("ements", "ement"),
    ("ing", ""),
    ("edly", ""),
    ("ies", "y"),
    ("ied", "y"),
    ("ses", "s"),
    ("es", ""),
    ("ed", ""),
    ("ly", ""),
    ("s", ""),
)

_MIN_STEM = 3


def _stem_uncached(token: str) -> str:
    if len(token) <= _MIN_STEM:
        return token
    for suffix, replacement in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= _MIN_STEM:
            candidate = token[: len(token) - len(suffix)] + replacement

            if len(candidate) > _MIN_STEM and candidate[-1] == candidate[-2]:
                candidate = candidate[:-1]
            return candidate
    return token


@lru_cache(maxsize=65536)
def stem(token: str) -> str:
    """Deterministic light stemmer."""
    return _stem_uncached(token)


def word_tokens(text: str) -> list[str]:
    """Lower-cased alphanumeric tokens, document order, duplicates preserved."""
    return [m.group(0).lower() for m in _word_re.finditer(text)]


def is_stopword(token: str) -> bool:
    return token in STOPWORDS


def content_tokens(text: str, *, use_stemming: bool = True) -> list[str]:
    """Tokens that carry meaning: no stopwords, no bare punctuation, optionally stemmed."""
    tokens = [t for t in word_tokens(text) if t not in STOPWORDS]
    if use_stemming:
        return [stem(t) for t in tokens]
    return tokens
