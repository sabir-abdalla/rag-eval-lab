"""Chunking-strategy comparison report."""

from __future__ import annotations

import argparse
import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict

from chunking.chunking import chunk_all
from common.anchors import (
    AnchorAmbiguousError,
    AnchorNotFoundError,
    AnchorResolution,
    QuestionResolution,
    group_chunks_by_doc,
    resolve_question,
)
from common.config import REPO_ROOT, get_settings
from common.io import read_models, stable_float, write_json
from common.types import Chunk, Document, GoldenQuestion, QueryType, Strategy
from ingest.ingest import load_corpus

__all__ = ["ChunkComparisonReport", "compare_strategies", "main"]

SCHEMA_VERSION: Final[str] = "1.0"
STRATEGY_ORDER: Final[tuple[Strategy, ...]] = (
    Strategy.FIXED,
    Strategy.RECURSIVE,
    Strategy.SEMANTIC,
)
FORMAT_ORDER: Final[tuple[str, ...]] = ("markdown", "python")
QUERY_TYPE_ORDER: Final[tuple[str, ...]] = tuple(query_type.value for query_type in QueryType)
DEFAULT_SWEEP_SIZES: Final[tuple[int, ...]] = (128, 256, 512)

HISTOGRAM_EDGES: Final[tuple[int, ...]] = (0, 64, 128, 256, 512, 1024, 2048)
UNDER_TOKENS: Final[int] = 64
OVER_TOKENS: Final[int] = 512

_QUESTION_OUTCOMES: Final[tuple[str, ...]] = (
    "single_chunk",
    "split_across_chunks",
    "split_across_boundary",
    "not_in_any_chunk",
)
_ANCHOR_OUTCOMES: Final[tuple[str, ...]] = (
    "single_chunk",
    "split_across_boundary",
    "not_in_any_chunk",
)


class LengthStats(TypedDict):
    mean: float | None
    median: float | None
    min: int | None
    max: int | None
    p90: float | None


class Histogram(TypedDict):
    bucket_edges: list[int]
    bucket_labels: list[str]
    bucket_counts: list[int]


class FormatBreakdown(TypedDict):
    n_documents: int
    chunk_count: int
    tokens: LengthStats
    chars: LengthStats
    histogram: Histogram
    pct_under_64_tokens: float | None
    pct_over_512_tokens: float | None


class RateBlock(TypedDict):
    """Counts and percentages for one outcome distribution."""

    n: int
    n_single_chunk: int
    n_split_across_chunks: int
    n_split_across_boundary: int
    n_not_in_any_chunk: int
    pct_single_chunk: float | None
    pct_split_across_chunks: float | None
    pct_split_across_boundary: float | None
    pct_not_in_any_chunk: float | None


class SelfSufficiency(TypedDict):
    available: bool
    note: str | None
    per_question: RateBlock
    per_single_anchor_question: RateBlock
    per_anchor: RateBlock
    by_query_type: dict[str, RateBlock]
    per_anchor_single_chunk_rate: float | None
    per_question_single_chunk_rate: float | None
    pct_split_across_chunks: float | None
    pct_split_across_boundary: float | None
    pct_not_in_any_chunk: float | None
    unresolved_evidence: list[str]


class StrategyReport(TypedDict):
    chunk_count: int
    n_documents: int
    tokens: LengthStats
    chars: LengthStats
    histogram: Histogram
    pct_under_64_tokens: float | None
    pct_over_512_tokens: float | None
    per_format: dict[str, FormatBreakdown]
    self_sufficiency: SelfSufficiency


class CorpusSummary(TypedDict):
    n_documents: int
    n_by_format: dict[str, int]
    total_chars: int
    total_tokens: int


class GoldenSummary(TypedDict):
    path: str
    available: bool
    n_questions: int | None
    n_answerable: int | None
    n_unanswerable: int | None
    note: str | None


class SweepRow(TypedDict):
    strategy: str
    chunk_size_tokens: int
    chunk_count: int
    mean_tokens: float | None
    per_anchor_single_chunk_rate: float | None
    per_question_single_chunk_rate: float | None
    pct_split_across_chunks: float | None
    pct_split_across_boundary: float | None
    pct_not_in_any_chunk: float | None


class Sweep(TypedDict):
    sizes: list[int]
    rows: list[SweepRow]


class ChunkComparisonReport(TypedDict):
    schema_version: str
    seed: int
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    corpus: CorpusSummary
    golden: GoldenSummary
    strategies: dict[str, StrategyReport]
    sweep: Sweep
    definitions: dict[str, str]
    deviations: list[str]


def _percentile(sorted_values: Sequence[int], quantile: float) -> float:
    """Linear-interpolated quantile of an already sorted integer sequence."""
    if not sorted_values:
        return 0.0
    position = quantile * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return float(sorted_values[lower]) * (1.0 - weight) + float(sorted_values[upper]) * weight


def _length_stats(values: Sequence[int]) -> LengthStats:
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None, "p90": None}
    ordered = sorted(values)
    return {
        "mean": stable_float(sum(ordered) / len(ordered)),
        "median": stable_float(_percentile(ordered, 0.5)),
        "min": ordered[0],
        "max": ordered[-1],
        "p90": stable_float(_percentile(ordered, 0.9)),
    }


def _bucket_labels(edges: Sequence[int]) -> list[str]:
    labels: list[str] = []
    for index, edge in enumerate(edges):
        if index + 1 < len(edges):
            labels.append(f"{edge}-{edges[index + 1] - 1}")
        else:
            labels.append(f"{edge}+")
    return labels


def _histogram(values: Sequence[int]) -> Histogram:
    counts = [0] * len(HISTOGRAM_EDGES)
    for value in values:
        index = bisect.bisect_right(HISTOGRAM_EDGES, value) - 1
        counts[max(index, 0)] += 1
    return {
        "bucket_edges": list(HISTOGRAM_EDGES),
        "bucket_labels": _bucket_labels(HISTOGRAM_EDGES),
        "bucket_counts": counts,
    }


def _pct(count: int, total: int) -> float | None:
    if total <= 0:
        return None
    return stable_float(100.0 * count / total)


def _count_under(values: Sequence[int], threshold: int) -> int:
    return sum(1 for value in values if value < threshold)


def _count_over(values: Sequence[int], threshold: int) -> int:
    return sum(1 for value in values if value > threshold)


@dataclass(frozen=True, slots=True)
class _ResolvedQuestion:
    """One golden question resolved against one chunk set."""

    qid: str
    query_type: str
    resolution: QuestionResolution


def _resolve_questions(
    questions: Sequence[GoldenQuestion],
    doc_texts: Mapping[str, str],
    chunks_by_doc: Mapping[str, Sequence[Chunk]],
) -> tuple[list[_ResolvedQuestion], list[str], int]:
    """Resolve every golden question with :mod:`common.anchors`."""
    resolved: list[_ResolvedQuestion] = []
    problems: list[str] = []
    n_unanswerable = 0
    for question in questions:
        if not question.is_answerable:
            n_unanswerable += 1
            continue
        try:
            resolution = resolve_question(question, doc_texts, chunks_by_doc)
        except (AnchorNotFoundError, AnchorAmbiguousError) as exc:
            problems.append(f"{question.qid}: {exc}")
            continue
        resolved.append(
            _ResolvedQuestion(
                qid=question.qid,
                query_type=question.query_type.value,
                resolution=resolution,
            )
        )
    return resolved, problems, n_unanswerable


def _classify_anchor(anchor: AnchorResolution) -> str:
    """``single_chunk`` / ``split_across_boundary`` / ``not_in_any_chunk`` for one anchor."""
    if anchor.covering_chunk_ids:
        return "single_chunk"
    if anchor.relevant_chunk_ids:
        return "split_across_boundary"
    return "not_in_any_chunk"


def _classify_question(resolution: QuestionResolution) -> str:
    """Classify one question: single chunk, dispersed, boundary-cut, or lost."""
    anchors = resolution.anchors
    if not anchors:  # pragma: no cover - answerable questions always carry evidence
        return "not_in_any_chunk"
    if any(not anchor.relevant_chunk_ids for anchor in anchors):
        return "not_in_any_chunk"
    covering = [set(anchor.covering_chunk_ids) for anchor in anchors]
    if set.intersection(*covering):
        return "single_chunk"
    if any(not chunk_ids for chunk_ids in covering):
        return "split_across_boundary"
    return "split_across_chunks"


def _empty_counts(outcomes: Sequence[str]) -> dict[str, int]:
    return dict.fromkeys(outcomes, 0)


def _rate_block(counts: Mapping[str, int], total: int) -> RateBlock:
    return {
        "n": total,
        "n_single_chunk": counts["single_chunk"],
        "n_split_across_chunks": counts.get("split_across_chunks", 0),
        "n_split_across_boundary": counts["split_across_boundary"],
        "n_not_in_any_chunk": counts["not_in_any_chunk"],
        "pct_single_chunk": _pct(counts["single_chunk"], total),
        "pct_split_across_chunks": _pct(counts.get("split_across_chunks", 0), total),
        "pct_split_across_boundary": _pct(counts["split_across_boundary"], total),
        "pct_not_in_any_chunk": _pct(counts["not_in_any_chunk"], total),
    }


def _null_rate_block() -> RateBlock:
    return _rate_block(_empty_counts(_QUESTION_OUTCOMES), 0)


def _unavailable_sufficiency(note: str) -> SelfSufficiency:
    return {
        "available": False,
        "note": note,
        "per_question": _null_rate_block(),
        "per_single_anchor_question": _null_rate_block(),
        "per_anchor": _null_rate_block(),
        "by_query_type": {},
        "per_anchor_single_chunk_rate": None,
        "per_question_single_chunk_rate": None,
        "pct_split_across_chunks": None,
        "pct_split_across_boundary": None,
        "pct_not_in_any_chunk": None,
        "unresolved_evidence": [],
    }


def _self_sufficiency(
    resolved: Sequence[_ResolvedQuestion],
    *,
    note: str | None,
    problems: Sequence[str],
) -> SelfSufficiency:
    question_counts = _empty_counts(_QUESTION_OUTCOMES)
    single_anchor_counts = _empty_counts(_QUESTION_OUTCOMES)
    anchor_counts = _empty_counts(_ANCHOR_OUTCOMES)
    by_type: dict[str, tuple[dict[str, int], int]] = {
        name: (_empty_counts(_QUESTION_OUTCOMES), 0) for name in QUERY_TYPE_ORDER
    }
    n_single_anchor_questions = 0
    n_anchors = 0
    for question in resolved:
        outcome = _classify_question(question.resolution)
        question_counts[outcome] += 1
        counts, total = by_type.get(question.query_type, (_empty_counts(_QUESTION_OUTCOMES), 0))
        counts[outcome] += 1
        by_type[question.query_type] = (counts, total + 1)
        if len(question.resolution.anchors) == 1:
            single_anchor_counts[outcome] += 1
            n_single_anchor_questions += 1
        for anchor in question.resolution.anchors:
            anchor_counts[_classify_anchor(anchor)] += 1
            n_anchors += 1

    per_question = _rate_block(question_counts, len(resolved))
    per_single_anchor_question = _rate_block(single_anchor_counts, n_single_anchor_questions)
    per_anchor = _rate_block(anchor_counts, n_anchors)
    return {
        "available": True,
        "note": note,
        "per_question": per_question,
        "per_single_anchor_question": per_single_anchor_question,
        "per_anchor": per_anchor,
        "by_query_type": {
            name: _rate_block(counts, total) for name, (counts, total) in by_type.items()
        },
        "per_anchor_single_chunk_rate": per_anchor["pct_single_chunk"],
        "per_question_single_chunk_rate": per_single_anchor_question["pct_single_chunk"],
        "pct_split_across_chunks": per_question["pct_split_across_chunks"],
        "pct_split_across_boundary": per_anchor["pct_split_across_boundary"],
        "pct_not_in_any_chunk": per_anchor["pct_not_in_any_chunk"],
        "unresolved_evidence": list(problems),
    }


def _format_of(doc: Document) -> str:
    raw = doc.metadata.get("format")
    if isinstance(raw, str) and raw:
        return raw
    suffix = doc.source_path.rsplit(".", 1)[-1].lower() if "." in doc.source_path else ""
    return {"md": "markdown", "py": "python"}.get(suffix, "unknown")


def _format_report(chunks: Sequence[Chunk], n_documents: int) -> FormatBreakdown:
    tokens = [chunk.token_count for chunk in chunks]
    chars = [chunk.char_count for chunk in chunks]
    return {
        "n_documents": n_documents,
        "chunk_count": len(chunks),
        "tokens": _length_stats(tokens),
        "chars": _length_stats(chars),
        "histogram": _histogram(tokens),
        "pct_under_64_tokens": _pct(_count_under(tokens, UNDER_TOKENS), len(tokens)),
        "pct_over_512_tokens": _pct(_count_over(tokens, OVER_TOKENS), len(tokens)),
    }


@dataclass(frozen=True, slots=True)
class _StrategyRun:
    """Everything the report needs from one (strategy, chunk-size) run."""

    strategy: str
    chunk_size_tokens: int
    chunk_count: int
    tokens: LengthStats
    chars: LengthStats
    histogram: Histogram
    pct_under_64_tokens: float | None
    pct_over_512_tokens: float | None
    per_format: dict[str, FormatBreakdown]
    sufficiency: SelfSufficiency


def _compute_run(
    docs: Sequence[Document],
    strategy: Strategy,
    *,
    seed: int,
    size: int,
    overlap: int,
    doc_formats: Mapping[str, str],
    doc_texts: Mapping[str, str],
    questions: Sequence[GoldenQuestion] | None,
    golden_note: str | None,
) -> _StrategyRun:
    chunks = chunk_all(
        docs, strategy, seed=seed, chunk_size_tokens=size, chunk_overlap_tokens=overlap
    )
    tokens = [chunk.token_count for chunk in chunks]
    chars = [chunk.char_count for chunk in chunks]

    formats: list[str] = list(FORMAT_ORDER)
    formats.extend(sorted(set(doc_formats.values()) - set(FORMAT_ORDER)))
    docs_by_format: dict[str, int] = dict.fromkeys(formats, 0)
    for doc in docs:
        name = doc_formats.get(doc.doc_id, "unknown")
        docs_by_format[name] = docs_by_format.get(name, 0) + 1
    chunks_by_format: dict[str, list[Chunk]] = {name: [] for name in formats}
    for chunk in chunks:
        chunks_by_format.setdefault(doc_formats.get(chunk.doc_id, "unknown"), []).append(chunk)

    if questions is None:
        sufficiency = _unavailable_sufficiency(golden_note or "golden set unavailable")
    else:
        chunks_by_doc = group_chunks_by_doc(chunks)
        resolved, problems, _ = _resolve_questions(questions, doc_texts, chunks_by_doc)
        sufficiency = _self_sufficiency(resolved, note=golden_note, problems=problems)

    return _StrategyRun(
        strategy=strategy.value,
        chunk_size_tokens=size,
        chunk_count=len(chunks),
        tokens=_length_stats(tokens),
        chars=_length_stats(chars),
        histogram=_histogram(tokens),
        pct_under_64_tokens=_pct(_count_under(tokens, UNDER_TOKENS), len(tokens)),
        pct_over_512_tokens=_pct(_count_over(tokens, OVER_TOKENS), len(tokens)),
        per_format={
            name: _format_report(chunks_by_format.get(name, []), docs_by_format.get(name, 0))
            for name in sorted(chunks_by_format)
        },
        sufficiency=sufficiency,
    )


def _strategy_report(run: _StrategyRun, n_documents: int) -> StrategyReport:
    return {
        "chunk_count": run.chunk_count,
        "n_documents": n_documents,
        "tokens": run.tokens,
        "chars": run.chars,
        "histogram": run.histogram,
        "pct_under_64_tokens": run.pct_under_64_tokens,
        "pct_over_512_tokens": run.pct_over_512_tokens,
        "per_format": run.per_format,
        "self_sufficiency": run.sufficiency,
    }


def _sweep_row(run: _StrategyRun) -> SweepRow:
    sufficiency = run.sufficiency
    return {
        "strategy": run.strategy,
        "chunk_size_tokens": run.chunk_size_tokens,
        "chunk_count": run.chunk_count,
        "mean_tokens": run.tokens["mean"],
        "per_anchor_single_chunk_rate": sufficiency["per_anchor_single_chunk_rate"],
        "per_question_single_chunk_rate": sufficiency["per_question_single_chunk_rate"],
        "pct_split_across_chunks": sufficiency["pct_split_across_chunks"],
        "pct_split_across_boundary": sufficiency["pct_split_across_boundary"],
        "pct_not_in_any_chunk": sufficiency["pct_not_in_any_chunk"],
    }


def _display_path(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _load_golden(path: Path | None) -> tuple[list[GoldenQuestion] | None, str | None]:
    if path is None:
        return None, "no golden path supplied; self-sufficiency metrics are null"
    if not path.exists():
        return None, (
            f"{_display_path(path)} does not exist yet; self-sufficiency metrics are null "
            "until the golden set is added"
        )
    return read_models(path, GoldenQuestion), None


def compare_strategies(
    docs: Sequence[Document],
    *,
    seed: int,
    golden_path: Path | None = None,
    chunk_size_tokens: int | None = None,
    chunk_overlap_tokens: int | None = None,
    sweep_sizes: Sequence[int] | None = None,
) -> ChunkComparisonReport:
    """Compare all three strategies on ``docs`` and return the report payload."""
    settings = get_settings()
    size = settings.chunk_size_tokens if chunk_size_tokens is None else chunk_size_tokens
    overlap = (
        settings.chunk_overlap_tokens if chunk_overlap_tokens is None else chunk_overlap_tokens
    )
    if size < 1:
        raise ValueError(f"chunk_size_tokens must be >= 1, got {size}")
    if not 0 <= overlap < size:
        raise ValueError(f"chunk_overlap_tokens must be in [0, {size}), got {overlap}")

    sweep = tuple(DEFAULT_SWEEP_SIZES) if sweep_sizes is None else tuple(sweep_sizes)
    for sweep_size in sweep:
        if sweep_size < 1:
            raise ValueError(f"sweep size must be >= 1, got {sweep_size}")
        if sweep_size <= overlap:
            raise ValueError(
                f"sweep size {sweep_size} must be greater than chunk_overlap_tokens {overlap}"
            )
    all_sizes = sorted({size, *sweep})

    doc_list = list(docs)
    doc_texts = {doc.doc_id: doc.text for doc in doc_list}
    doc_formats = {doc.doc_id: _format_of(doc) for doc in doc_list}
    n_by_format: dict[str, int] = dict.fromkeys(FORMAT_ORDER, 0)
    for name in doc_formats.values():
        n_by_format[name] = n_by_format.get(name, 0) + 1

    golden = Path(golden_path) if golden_path is not None else None
    questions, golden_note = _load_golden(golden)
    n_unanswerable = 0 if questions is None else sum(1 for q in questions if not q.is_answerable)

    runs: dict[tuple[str, int], _StrategyRun] = {}
    for candidate_size in all_sizes:
        for strategy in STRATEGY_ORDER:
            runs[(strategy.value, candidate_size)] = _compute_run(
                doc_list,
                strategy,
                seed=seed,
                size=candidate_size,
                overlap=overlap,
                doc_formats=doc_formats,
                doc_texts=doc_texts,
                questions=questions,
                golden_note=golden_note,
            )

    strategies = {
        strategy.value: _strategy_report(runs[(strategy.value, size)], len(doc_list))
        for strategy in STRATEGY_ORDER
    }
    sweep_rows = [
        _sweep_row(runs[(strategy.value, candidate_size)])
        for candidate_size in sorted(sweep)
        for strategy in STRATEGY_ORDER
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "chunk_size_tokens": size,
        "chunk_overlap_tokens": overlap,
        "corpus": {
            "n_documents": len(doc_list),
            "n_by_format": n_by_format,
            "total_chars": sum(doc.char_count for doc in doc_list),
            "total_tokens": sum(doc.token_count for doc in doc_list),
        },
        "golden": {
            "path": _display_path(golden),
            "available": questions is not None,
            "n_questions": None if questions is None else len(questions),
            "n_answerable": None if questions is None else len(questions) - n_unanswerable,
            "n_unanswerable": None if questions is None else n_unanswerable,
            "note": golden_note,
        },
        "strategies": strategies,
        "sweep": {"sizes": sorted(sweep), "rows": sweep_rows},
        "definitions": dict(_DEFINITIONS),
        "deviations": list(_DEVIATIONS),
    }


_DEFINITIONS: Final[dict[str, str]] = {
    "length_units": (
        "Lengths are measured on the normalised document text; token counts use "
        "llm.tokenizer.count_tokens (4-character alphanumeric pieces, one token per "
        "punctuation mark)."
    ),
    "p90": "90th percentile with linear interpolation over the chunk-length distribution.",
    "histogram": (
        "Half-open buckets [edge_i, edge_i+1); the last bucket is open-ended (>= last edge). "
        "Bucket label edge_i-edge_i+1-1."
    ),
    "pct_under_64_tokens": "Percentage (0-100) of chunks with token_count < 64.",
    "pct_over_512_tokens": "Percentage (0-100) of chunks with token_count > 512.",
    "per_format": (
        "Per-format statistics are reported separately so that the 267 tiny Python examples "
        "cannot be hidden by the 159 prose pages (and vice versa)."
    ),
    "self_sufficiency_units": (
        "Percentages in [0, 100]; counts are reported alongside. Only answerable questions "
        "whose anchors resolve exactly are counted; unanswerable questions carry no evidence "
        "(schema §3) and are excluded. Anchor coverage and relevance come from "
        "common.anchors (covered = span fully contained, relevant = >= 50 % overlap)."
    ),
    "per_anchor": (
        "Outcome per evidence anchor: single_chunk = some chunk fully contains it; "
        "split_across_boundary = no chunk contains it but a chunk overlaps >= 50 %; "
        "not_in_any_chunk = no chunk overlaps >= 50 %, i.e. text was lost."
    ),
    "per_question": (
        "Outcome per answerable question: single_chunk = one chunk contains all of its "
        "anchors (top-1 self-sufficient); split_across_chunks = all anchors covered but "
        "dispersed over chunks/documents; split_across_boundary = an anchor was cut; "
        "not_in_any_chunk = an anchor was lost. Synthesis questions are multi-document by "
        "schema, so this rate is diluted by them; use per_single_anchor_question."
    ),
    "per_single_anchor_question": (
        "Same outcome, restricted to questions with exactly one evidence anchor (lookup + "
        "exact_term). per_question_single_chunk_rate is this block's pct_single_chunk: the "
        "fair 'is one chunk enough?' rate."
    ),
    "per_anchor_single_chunk_rate": (
        "Share of evidence anchors fully contained in at least one chunk. The direct measure "
        "of boundary truncation."
    ),
    "sweep": (
        "Rows are ordered by (chunk_size_tokens, strategy). Each row repeats the three "
        "self-sufficiency rates for that (strategy, size) so the strategies' divergence as "
        "chunks shrink is visible without reading the full per-strategy blocks."
    ),
    "evidence_resolution": (
        "Resolution is delegated to common.anchors, shared with the evaluation suite: exact "
        "substring search, char_start must equal a located index, ambiguous anchors are "
        "rejected. Unresolvable questions are listed in unresolved_evidence and excluded "
        "from the percentages."
    ),
    "recursive_strategy": (
        "Sentence-granular merging (code blocks at line granularity) to the target size; "
        "heading and paragraph boundaries are preferred cut points when at least 32 tokens "
        "remain, and the 50-token overlap is a target that unit boundaries can reduce but "
        "never exceed."
    ),
    "semantic_strategy": (
        "Breakpoints sit where adjacent 3-unit windows have cosine similarity below the "
        "25th percentile of that document's own window-similarity distribution; 0-token "
        "overlap, and breakpoints that would leave < 32 tokens are ignored."
    ),
}

_DEVIATIONS: Final[tuple[str, ...]] = (
    "Markdown headings inside fenced code blocks are not headings. "
    "common.text.extract_headings is a pure ATX scan, which turns Python comments in code "
    "fences into headings (20 false headings across 5 corpus documents); ingest masks "
    "fenced lines before calling it.",
    "Python documents have no ATX headings, so metadata.headings holds the module-level "
    "def/class names and metadata.section_count == len(headings) still holds.",
)


def _fmt(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _print_summary(report: ChunkComparisonReport, out_path: Path) -> None:
    corpus = report["corpus"]
    formats = ", ".join(f"{name}={count}" for name, count in sorted(corpus["n_by_format"].items()))
    print(f"corpus: {corpus['n_documents']} documents ({formats})")
    print(
        f"chunk_size={report['chunk_size_tokens']} overlap={report['chunk_overlap_tokens']} "
        f"seed={report['seed']}"
    )
    print(
        f"{'strategy':<10}{'chunks':>8}{'mean_tok':>10}{'<64tok%':>9}{'>512tok%':>10}"
        f"{'anchor1%':>10}{'q_single%':>11}{'boundary%':>11}{'lost%':>8}"
    )
    for name in sorted(report["strategies"]):
        block = report["strategies"][name]
        sufficiency = block["self_sufficiency"]
        print(
            f"{name:<10}{block['chunk_count']:>8}{_fmt(block['tokens']['mean']):>10}"
            f"{_fmt(block['pct_under_64_tokens']):>9}"
            f"{_fmt(block['pct_over_512_tokens']):>10}"
            f"{_fmt(sufficiency['per_anchor_single_chunk_rate']):>10}"
            f"{_fmt(sufficiency['per_question_single_chunk_rate']):>11}"
            f"{_fmt(sufficiency['pct_split_across_boundary']):>11}"
            f"{_fmt(sufficiency['pct_not_in_any_chunk']):>8}"
        )
    for name in sorted(report["strategies"]):
        block = report["strategies"][name]
        parts = [
            f"{fmt}: {entry['chunk_count']} chunks, mean {_fmt(entry['tokens']['mean'])} tok"
            for fmt, entry in sorted(block["per_format"].items())
        ]
        print(f"  {name:<9} " + " | ".join(parts))

    print(
        "\nsweep (chunk_size x strategy):"
        f"\n{'size':>6}  {'strategy':<10}{'chunks':>8}{'mean_tok':>10}"
        f"{'anchor1%':>10}{'q_single%':>11}{'chunks%':>9}{'boundary%':>11}{'lost%':>8}"
    )
    for row in report["sweep"]["rows"]:
        print(
            f"{row['chunk_size_tokens']:>6}  {row['strategy']:<10}{row['chunk_count']:>8}"
            f"{_fmt(row['mean_tokens']):>10}"
            f"{_fmt(row['per_anchor_single_chunk_rate']):>10}"
            f"{_fmt(row['per_question_single_chunk_rate']):>11}"
            f"{_fmt(row['pct_split_across_chunks']):>9}"
            f"{_fmt(row['pct_split_across_boundary']):>11}"
            f"{_fmt(row['pct_not_in_any_chunk']):>8}"
        )

    golden = report["golden"]
    if not golden["available"]:
        print(f"\ngolden: unavailable - {golden['note']}")
    else:
        print(
            f"\ngolden: {golden['n_questions']} questions from {golden['path']} "
            f"({golden['n_unanswerable']} unanswerable excluded)"
        )
        unresolved = report["strategies"][STRATEGY_ORDER[0].value]["self_sufficiency"][
            "unresolved_evidence"
        ]
        if unresolved:
            print(f"  unresolved evidence anchors: {len(unresolved)} (see report)")
    print(f"wrote {_display_path(out_path)}")


def _parse_sizes(value: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid comma-separated size list: {value!r}") from exc
    if not sizes:
        raise argparse.ArgumentTypeError("at least one sweep size is required")
    return sizes


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -m chunking.chunk_compare``."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        prog="python -m chunking.chunk_compare",
        description="Compare chunking strategies and write reports/chunk_comparison.json.",
    )
    parser.add_argument("--corpus", type=Path, default=None, help="corpus root (default: config)")
    parser.add_argument(
        "--golden",
        type=Path,
        default=None,
        help="golden qa.jsonl (default: config; may be absent)",
    )
    parser.add_argument("--out", type=Path, default=None, help="output JSON path")
    parser.add_argument("--seed", type=int, default=None, help="global seed (default: config)")
    parser.add_argument("--chunk-size", type=int, default=None, help="chunk size in tokens")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="overlap in tokens")
    parser.add_argument(
        "--sweep-sizes",
        type=_parse_sizes,
        default=None,
        help=f"comma-separated chunk sizes for the sweep (default: {DEFAULT_SWEEP_SIZES})",
    )
    args = parser.parse_args(argv)

    corpus_root = args.corpus if args.corpus is not None else settings.corpus_dir
    golden_path = args.golden if args.golden is not None else settings.golden_path
    out_path = args.out if args.out is not None else settings.reports_dir / "chunk_comparison.json"
    seed = settings.seed if args.seed is None else args.seed
    try:
        docs = load_corpus(corpus_root)
        report = compare_strategies(
            docs,
            seed=seed,
            golden_path=golden_path,
            chunk_size_tokens=args.chunk_size,
            chunk_overlap_tokens=args.chunk_overlap,
            sweep_sizes=args.sweep_sizes,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    write_json(out_path, report)
    _print_summary(report, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
