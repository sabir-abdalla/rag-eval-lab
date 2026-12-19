"""Chunking strategies."""

from __future__ import annotations

import bisect
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from common.config import get_settings
from common.text import split_paragraphs
from common.types import Chunk, Document, Strategy, make_chunk_id, sha256_text
from llm.embeddings import EmbeddingProvider, FloatMatrix, get_embedder
from llm.tokenizer import TOKEN_EQUIV_CHARS, count_tokens

__all__ = [
    "DEFAULT_CHUNK_OVERLAP_TOKENS",
    "DEFAULT_CHUNK_SIZE_TOKENS",
    "MIN_CHUNK_TOKENS",
    "SEMANTIC_BREAKPOINT_PERCENTILE",
    "SEMANTIC_WINDOW_UNITS",
    "chunk_all",
    "chunk_document",
]

DEFAULT_CHUNK_SIZE_TOKENS: Final[int] = 512
DEFAULT_CHUNK_OVERLAP_TOKENS: Final[int] = 50

SEMANTIC_WINDOW_UNITS: Final[int] = 3

SEMANTIC_BREAKPOINT_PERCENTILE: Final[float] = 0.25

MIN_CHUNK_TOKENS: Final[int] = 32

_FORMAT_BY_SUFFIX: Final[dict[str, str]] = {".md": "markdown", ".py": "python"}


_TOKEN_PIECE_RE = re.compile(r"\w+|[^\w\s]")
_ATX_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_HEADING_ATTRIBUTES = re.compile(r"\s*\{[^{}]*\}\s*$")
_FENCE_OPENERS: Final[tuple[str, ...]] = ("```", "~~~")
_PY_CONSTRUCT_RE = re.compile(r"^(?:async[ \t]+def|def|class)[ \t]+([A-Za-z_][A-Za-z0-9_]*)")
_PY_DECORATOR_RE = re.compile(r"^@[A-Za-z_]")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


class _TokenLattice:
    """Offset-addressable token boundaries."""

    __slots__ = ("_ends", "_starts")

    def __init__(self, text: str) -> None:
        starts: list[int] = []
        ends: list[int] = []
        for match in _TOKEN_PIECE_RE.finditer(text):
            piece = match.group(0)
            piece_start = match.start()
            if piece.isalnum() and len(piece) > TOKEN_EQUIV_CHARS:
                for offset in range(0, len(piece), TOKEN_EQUIV_CHARS):
                    starts.append(piece_start + offset)
                    ends.append(min(piece_start + offset + TOKEN_EQUIV_CHARS, match.end()))
            else:
                starts.append(piece_start)
                ends.append(match.end())
        self._starts = starts
        self._ends = ends

    def __len__(self) -> int:
        return len(self._starts)

    def start(self, index: int) -> int:
        return self._starts[index]

    def end(self, index: int) -> int:
        return self._ends[index]

    def indices(self, start: int, end: int) -> range:
        """Index range of atoms lying wholly inside ``[start, end)``."""
        if end <= start:
            return range(0)
        return range(
            bisect.bisect_right(self._ends, start),
            bisect.bisect_right(self._ends, end),
        )

    def count(self, start: int, end: int) -> int:
        """Number of tokens inside ``[start, end)``; 0 for whitespace-only spans."""
        if end <= start:
            return 0
        return max(0, bisect.bisect_right(self._ends, end) - bisect.bisect_right(self._ends, start))


@dataclass(frozen=True, slots=True)
class _Unit:
    start: int
    end: int
    kind: str
    heading: str | None = None


def _lines(text: str) -> list[tuple[int, int, str]]:
    """``(start, end, line)`` for every line; ``end`` excludes the newline."""
    result: list[tuple[int, int, str]] = []
    offset = 0
    for raw in text.split("\n"):
        result.append((offset, offset + len(raw), raw))
        offset += len(raw) + 1
    return result


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Shrink a span so it starts and ends on non-whitespace; ``None`` if it is blank."""
    low = max(0, start)
    high = min(len(text), end)
    while low < high and text[low].isspace():
        low += 1
    while high > low and text[high - 1].isspace():
        high -= 1
    if low >= high:
        return None
    return low, high


def _heading_text(line: str) -> str:
    match = _ATX_HEADING_RE.match(line.rstrip())
    if match is None:
        return ""
    return _HEADING_ATTRIBUTES.sub("", match.group(2)).strip()


def _markdown_units(text: str) -> list[_Unit]:
    """Paragraph / heading / fenced-code units for a Markdown page."""
    units: list[_Unit] = []
    lines = _lines(text)
    fence: str | None = None
    fence_start = 0
    block_start: int | None = None
    block_end = 0

    def flush_block() -> None:
        nonlocal block_start
        if block_start is not None and block_end > block_start:
            units.append(_Unit(block_start, block_end, "prose"))
        block_start = None

    for start, _end, line in lines:
        stripped = line.strip()
        if fence is not None:
            if stripped.startswith(fence):
                units.append(_Unit(fence_start, start + len(line.rstrip()), "code"))
                fence = None
            continue
        opener = next((marker for marker in _FENCE_OPENERS if stripped.startswith(marker)), None)
        if opener is not None:
            flush_block()
            fence = opener
            fence_start = start
            continue
        if _ATX_HEADING_RE.match(line) is not None:
            flush_block()
            units.append(
                _Unit(start, start + len(line.rstrip()), "heading", _heading_text(line) or None)
            )
            continue
        if not stripped:
            flush_block()
            continue
        if block_start is None:
            block_start = start
        block_end = start + len(line.rstrip())

    if fence is not None:
        units.append(_Unit(fence_start, len(text), "code"))
    else:
        flush_block()
    return units


def _python_units(text: str) -> list[_Unit]:
    """Top-level ``def``/``class`` (plus decorators) blocks for a Python example."""
    units: list[_Unit] = []
    lines = _lines(text)
    block_start: int | None = None
    block_end = 0
    heading: str | None = None
    for index, (start, _end, line) in enumerate(lines):
        if not line.strip():
            continue
        if block_start is None:
            block_start = start
        construct = _PY_CONSTRUCT_RE.match(line)
        if construct is not None:
            construct_start = start
            lookback = index - 1
            while lookback >= 0 and _PY_DECORATOR_RE.match(lines[lookback][2]) is not None:
                construct_start = lines[lookback][0]
                lookback -= 1
            if block_start is not None and construct_start > block_start:
                if block_end > construct_start:
                    block_end = construct_start
                units.append(_Unit(block_start, block_end, "code", heading))
                block_start = construct_start
            heading = construct.group(1)
        block_end = start + len(line.rstrip())
    if block_start is not None and block_end > block_start:
        units.append(_Unit(block_start, block_end, "code", heading))
    return units


def _paragraph_units(text: str) -> list[_Unit]:
    return [_Unit(start, end, "prose") for start, end in split_paragraphs(text)]


def _document_format(doc: Document) -> str | None:
    raw = doc.metadata.get("format")
    if isinstance(raw, str):
        return raw
    suffix = f".{doc.source_path.rsplit('.', 1)[-1].lower()}" if "." in doc.source_path else ""
    return _FORMAT_BY_SUFFIX.get(suffix)


def _units_for(text: str, fmt: str | None) -> list[_Unit]:
    if fmt == "markdown":
        return _markdown_units(text)
    if fmt == "python":
        return _python_units(text)
    return _paragraph_units(text)


def _line_pieces(
    text: str, lines: Sequence[tuple[int, int, str]], start: int, end: int
) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    for line_start, line_end, _ in lines:
        if line_end <= start:
            continue
        if line_start >= end:
            break
        trimmed = _trim_span(text, max(line_start, start), min(line_end, end))
        if trimmed is not None:
            pieces.append(trimmed)
    return pieces


def _sentence_pieces(text: str, start: int, end: int) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    cursor = start
    for match in _SENTENCE_BOUNDARY_RE.finditer(text, start, end):
        trimmed = _trim_span(text, cursor, match.start())
        if trimmed is not None:
            pieces.append(trimmed)
        cursor = match.end()
    trimmed = _trim_span(text, cursor, end)
    if trimmed is not None:
        pieces.append(trimmed)
    return pieces


def _atom_pieces(
    lattice: _TokenLattice, start: int, end: int, budget: int
) -> list[tuple[int, int]]:
    indices = lattice.indices(start, end)
    pieces: list[tuple[int, int]] = []
    for offset in range(0, len(indices), budget):
        first = indices.start + offset
        last = min(indices.start + offset + budget, indices.stop) - 1
        if last < first:
            continue
        pieces.append((lattice.start(first), lattice.end(last)))
    return pieces


def _expand_units(
    text: str,
    units: Sequence[_Unit],
    *,
    budget: int,
    lattice: _TokenLattice,
    lines: Sequence[tuple[int, int, str]],
    force: bool,
) -> list[_Unit]:
    """Split units that exceed ``budget`` (or all units when ``force``)."""
    expanded: list[_Unit] = []
    for unit in units:
        if not force and lattice.count(unit.start, unit.end) <= budget:
            expanded.append(unit)
            continue
        if unit.kind == "code":
            pieces = _line_pieces(text, lines, unit.start, unit.end)
        elif unit.kind == "heading":
            pieces = [(unit.start, unit.end)]
        else:
            pieces = _sentence_pieces(text, unit.start, unit.end)
        for piece_start, piece_end in pieces:
            if lattice.count(piece_start, piece_end) <= budget:
                expanded.append(_Unit(piece_start, piece_end, unit.kind, unit.heading))
            else:
                expanded.extend(
                    _Unit(atom_start, atom_end, "atom", unit.heading)
                    for atom_start, atom_end in _atom_pieces(
                        lattice, piece_start, piece_end, budget
                    )
                )
    return expanded


def _next_start(
    units: Sequence[_Unit],
    first: int,
    stop: int,
    *,
    budget: int,
    overlap: int,
    lattice: _TokenLattice,
) -> int:
    """First unit of the next chunk, carrying at most ``overlap`` tokens of overlap."""
    candidate = stop
    while candidate - 1 > first and (
        lattice.count(units[candidate - 1].start, units[stop - 1].end) <= overlap
    ):
        candidate -= 1
    if candidate < stop and lattice.count(units[candidate].start, units[stop].end) > budget:
        candidate = stop
    return max(candidate, first + 1)


def _preferred_break(
    units: Sequence[_Unit],
    first: int,
    stop: int,
    lattice: _TokenLattice,
    paragraph_ends: frozenset[int],
) -> int:
    """Latest preferred boundary in ``(first, stop)`` that leaves a big-enough chunk."""
    for candidate in range(stop - 1, first, -1):
        opens_heading = units[candidate].heading is not None
        closes_paragraph = units[candidate - 1].end in paragraph_ends
        if not (opens_heading or closes_paragraph):
            continue
        if lattice.count(units[first].start, units[candidate - 1].end) >= MIN_CHUNK_TOKENS:
            return candidate
    return stop


def _merge_units(
    units: Sequence[_Unit],
    *,
    budget: int,
    overlap: int,
    lattice: _TokenLattice,
    paragraph_ends: frozenset[int],
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    index = 0
    total = len(units)
    while index < total:
        chunk_start = units[index].start
        stop = index
        while stop < total and lattice.count(chunk_start, units[stop].end) <= budget:
            stop += 1
        if stop == index:
            stop = index + 1
        elif stop < total:
            stop = _preferred_break(units, index, stop, lattice, paragraph_ends)
        spans.append((chunk_start, units[stop - 1].end))
        if stop >= total:
            break
        index = _next_start(units, index, stop, budget=budget, overlap=overlap, lattice=lattice)
    return spans


def _fixed_spans(lattice: _TokenLattice, budget: int, overlap: int) -> list[tuple[int, int]]:
    total = len(lattice)
    if total == 0:
        return []
    spans: list[tuple[int, int]] = []
    index = 0
    while index < total:
        stop = min(index + budget, total)
        spans.append((lattice.start(index), lattice.end(stop - 1)))
        if stop >= total:
            break
        advance = stop - overlap
        index = advance if advance > index else index + 1
    return spans


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Linear-interpolated quantile of an already sorted sequence (deterministic)."""
    if not sorted_values:
        return 0.0
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower]) * (1.0 - weight) + float(sorted_values[upper]) * weight


def _window_similarities(
    text: str, units: Sequence[_Unit], embedder: EmbeddingProvider
) -> list[float]:
    windows = [
        text[units[index].start : units[index + SEMANTIC_WINDOW_UNITS - 1].end]
        for index in range(len(units) - SEMANTIC_WINDOW_UNITS + 1)
    ]
    vectors: FloatMatrix = embedder.embed(windows)
    return [float(value) for value in np.sum(vectors[:-1] * vectors[1:], axis=1)]


def _semantic_spans(
    text: str,
    units: Sequence[_Unit],
    *,
    budget: int,
    lattice: _TokenLattice,
    embedder: EmbeddingProvider,
) -> list[tuple[int, int]]:
    if not units:
        return []
    breakpoints: set[int] = set()
    if len(units) > SEMANTIC_WINDOW_UNITS:
        similarities = _window_similarities(text, units, embedder)
        threshold = _percentile(sorted(similarities), SEMANTIC_BREAKPOINT_PERCENTILE)

        breakpoints = {
            index + SEMANTIC_WINDOW_UNITS
            for index, similarity in enumerate(similarities)
            if similarity < threshold
        }

    spans: list[tuple[int, int]] = []
    segment_start = units[0].start
    previous_end = units[0].end
    for index, unit in enumerate(units):
        if index > 0:
            too_big = lattice.count(segment_start, unit.end) > budget
            break_here = index in breakpoints and (
                lattice.count(segment_start, previous_end) >= MIN_CHUNK_TOKENS
            )
            if too_big or break_here:
                spans.append((segment_start, previous_end))
                segment_start = unit.start
        previous_end = unit.end
    spans.append((segment_start, previous_end))
    return spans


def _resolve_strategy(strategy: Strategy | str) -> Strategy:
    return strategy if isinstance(strategy, Strategy) else Strategy(strategy)


def _validate_params(chunk_size_tokens: int, chunk_overlap_tokens: int) -> None:
    if chunk_size_tokens < 1:
        raise ValueError(f"chunk_size_tokens must be >= 1, got {chunk_size_tokens}")
    if not 0 <= chunk_overlap_tokens < chunk_size_tokens:
        raise ValueError(
            "chunk_overlap_tokens must satisfy 0 <= overlap < chunk_size_tokens, got "
            f"{chunk_overlap_tokens} vs {chunk_size_tokens}"
        )


def _heading_index(headings: Sequence[tuple[int, str]]) -> tuple[list[int], list[str]]:
    offsets = [offset for offset, _ in headings]
    titles = [title for _, title in headings]
    return offsets, titles


def _heading_at(offsets: Sequence[int], titles: Sequence[str], position: int, default: str) -> str:
    if not offsets:
        return default
    found = bisect.bisect_right(offsets, position) - 1
    return titles[found] if found >= 0 else default


def _build_chunks(
    doc: Document,
    strategy: Strategy,
    spans: Sequence[tuple[int, int]],
    lattice: _TokenLattice,
    heading_offsets: Sequence[int],
    heading_titles: Sequence[str],
) -> list[Chunk]:
    text = doc.text
    chunks: list[Chunk] = []
    previous_start = -1
    previous_end = 0
    for raw_start, raw_end in spans:
        trimmed = _trim_span(text, raw_start, raw_end)
        if trimmed is None:
            continue
        start, end = trimmed
        if start <= previous_start:
            raise ValueError(
                f"non-monotonic chunk span in {doc.doc_id}: {start} after {previous_start}"
            )
        piece = text[start:end]
        tokens = count_tokens(piece)
        expected = lattice.count(start, end)
        if tokens != expected:
            raise ValueError(
                f"token/boundary mismatch in {doc.doc_id} at [{start},{end}): "
                f"count_tokens={tokens}, lattice={expected}"
            )
        overlap = lattice.count(start, previous_end)
        ordinal = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=make_chunk_id(strategy, doc.doc_id, ordinal),
                doc_id=doc.doc_id,
                strategy=strategy,
                ordinal=ordinal,
                text=piece,
                char_start=start,
                char_end=end,
                char_count=len(piece),
                token_count=tokens,
                content_sha256=sha256_text(piece),
                metadata={
                    "section_heading": _heading_at(
                        heading_offsets, heading_titles, start, doc.title
                    ),
                    "overlap_tokens": overlap,
                },
            )
        )
        previous_start = start
        previous_end = end
    return chunks


def _chunk_document(
    doc: Document,
    strategy: Strategy,
    *,
    seed: int,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    embedder: EmbeddingProvider | None,
) -> list[Chunk]:
    _validate_params(chunk_size_tokens, chunk_overlap_tokens)
    text = doc.text
    lattice = _TokenLattice(text)
    units = _units_for(text, _document_format(doc))
    headings = [(unit.start, unit.heading) for unit in units if unit.heading]
    heading_offsets, heading_titles = _heading_index(headings)

    if strategy is Strategy.FIXED:
        spans = _fixed_spans(lattice, chunk_size_tokens, chunk_overlap_tokens)
    elif strategy is Strategy.RECURSIVE:
        expanded = _expand_units(
            text,
            units,
            budget=chunk_size_tokens,
            lattice=lattice,
            lines=_lines(text),
            force=True,
        )
        paragraph_ends = frozenset(unit.end for unit in units if unit.kind in {"prose", "code"})
        spans = _merge_units(
            expanded,
            budget=chunk_size_tokens,
            overlap=chunk_overlap_tokens,
            lattice=lattice,
            paragraph_ends=paragraph_ends,
        )
    else:
        granular = _expand_units(
            text,
            units,
            budget=chunk_size_tokens,
            lattice=lattice,
            lines=_lines(text),
            force=True,
        )
        spans = _semantic_spans(
            text,
            granular,
            budget=chunk_size_tokens,
            lattice=lattice,
            embedder=embedder if embedder is not None else _default_embedder(),
        )

    return _build_chunks(doc, strategy, spans, lattice, heading_offsets, heading_titles)


def _default_embedder() -> EmbeddingProvider:
    """Embedder resolved from the configuration surface."""
    settings = get_settings()
    return get_embedder(
        settings.embedding_provider, settings.embedding_model, settings.embedding_dim
    )


def chunk_document(
    doc: Document,
    strategy: Strategy | str,
    *,
    seed: int,
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS,
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Chunk one document with ``strategy``; offsets index into ``doc.text`` exactly."""
    return _chunk_document(
        doc,
        _resolve_strategy(strategy),
        seed=seed,
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        embedder=None,
    )


def chunk_all(
    docs: Sequence[Document],
    strategy: Strategy | str,
    *,
    seed: int,
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS,
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Chunk every document and return chunks sorted by ``(doc_id, ordinal)``."""
    resolved = _resolve_strategy(strategy)
    _validate_params(chunk_size_tokens, chunk_overlap_tokens)
    embedder = _default_embedder() if resolved is Strategy.SEMANTIC else None
    chunks: list[Chunk] = []
    for doc in sorted(docs, key=lambda document: document.doc_id):
        chunks.extend(
            _chunk_document(
                doc,
                resolved,
                seed=seed,
                chunk_size_tokens=chunk_size_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                embedder=embedder,
            )
        )
    chunks.sort(key=lambda chunk: (chunk.doc_id, chunk.ordinal))
    return chunks
