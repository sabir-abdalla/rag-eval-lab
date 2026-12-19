"""Text normalisation shared by ingestion, chunking and the golden-set resolver."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator

__all__ = [
    "WORD_RE",
    "extract_headings",
    "first_h1",
    "normalize_text",
    "split_paragraphs",
    "split_sentences",
]

WORD_RE = re.compile(r"[A-Za-z0-9_]+(?:[.'\-][A-Za-z0-9_]+)*")

_LINE_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)
_MANY_BLANK_LINES = re.compile(r"\n{3,}")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)


def normalize_text(text: str) -> str:
    """Canonicalise document text."""
    if text.startswith("\ufeff"):
        text = text[1:]
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    text = _LINE_TRAILING_WS.sub("", text)
    text = _MANY_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def split_paragraphs(text: str) -> Iterator[tuple[int, int]]:
    """Yield ``(start, end)`` offsets of blank-line-separated blocks."""
    offset = 0
    for block in text.split("\n\n"):
        start = offset
        end = start + len(block)
        if block.strip():
            yield start, end
        offset = end + 2


def split_sentences(text: str) -> list[str]:
    """Naive but deterministic sentence splitter (no model, no network)."""
    return [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]


def extract_headings(text: str) -> list[str]:
    """ATX heading titles in document order."""
    return [m.group(2).strip() for m in _ATX_HEADING.finditer(text)]


def first_h1(text: str) -> str | None:
    """First level-1 ATX heading, if any."""
    for match in _ATX_HEADING.finditer(text):
        if len(match.group(1)) == 1:
            return match.group(2).strip()
    return None
