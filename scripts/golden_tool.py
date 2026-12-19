"""Golden-dataset tooling: corpus digest and anchor validation."""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from common.io import read_jsonl, read_models
from common.text import extract_headings, first_h1, normalize_text
from common.types import GoldenQuestion, QueryType, make_doc_id, sha256_text

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = REPO_ROOT / "data" / "raw"
DEFAULT_GOLDEN = REPO_ROOT / "data" / "golden" / "qa.jsonl"

ALLOWED_SUFFIXES = frozenset({".md", ".py"})
SKIP_NAMES = frozenset({"manifest.json"})

ANCHOR_MIN = 20
ANCHOR_MAX = 400
TARGET_COUNTS: dict[QueryType, int] = {
    QueryType.LOOKUP: 12,
    QueryType.SYNTHESIS: 8,
    QueryType.EXACT_TERM: 8,
    QueryType.UNANSWERABLE: 8,
}
MIN_QUESTIONS = 30
MAX_QUESTIONS = 50


MIN_DISTINCT_DOCS = 20


@dataclass(frozen=True, slots=True)
class CorpusDoc:
    doc_id: str
    source_path: str
    title: str
    text: str


def load_documents(corpus: Path = DEFAULT_CORPUS) -> list[CorpusDoc]:
    """Load the corpus with the same normalisation the ingester must apply."""
    docs: list[CorpusDoc] = []
    for path in sorted(corpus.rglob("*")):
        if not path.is_file() or path.suffix not in ALLOWED_SUFFIXES:
            continue
        if path.name in SKIP_NAMES:
            continue
        relpath = path.relative_to(corpus).as_posix()
        text = normalize_text(path.read_text(encoding="utf-8", errors="replace"))
        if not text.strip():
            continue
        docs.append(
            CorpusDoc(
                doc_id=make_doc_id(relpath),
                source_path=relpath,
                title=first_h1(text) or path.stem,
                text=text,
            )
        )
    return docs


def _find_anchor(text: str, anchor: str) -> list[int]:
    """All start offsets where ``anchor`` occurs in ``text``."""
    positions: list[int] = []
    start = 0
    while True:
        found = text.find(anchor, start)
        if found < 0:
            return positions
        positions.append(found)
        start = found + 1


def validate_golden(
    *,
    golden_path: Path = DEFAULT_GOLDEN,
    corpus: Path = DEFAULT_CORPUS,
) -> tuple[list[str], list[str]]:
    """Return ``(errors, warnings)`` for a golden dataset."""
    errors: list[str] = []
    warnings: list[str] = []

    if not golden_path.exists():
        return [f"golden dataset not found at {golden_path}"], []

    docs = {doc.doc_id: doc for doc in load_documents(corpus)}
    if not docs:
        return [f"no documents loaded from {corpus}"], []

    raw_rows = read_jsonl(golden_path)
    qid_counts = Counter(str(row.get("qid", "<missing>")) for row in raw_rows)
    for qid, count in sorted(qid_counts.items()):
        if count > 1:
            errors.append(f"duplicate qid {qid!r} appears {count} times")

    try:
        questions = read_models(golden_path, GoldenQuestion)
    except ValueError as exc:
        return [*errors, f"schema validation failed: {exc}"], warnings

    evidence_docs: set[str] = set()
    for question in questions:
        for index, evidence in enumerate(question.evidence):
            where = f"{question.qid} evidence[{index}]"
            doc = docs.get(evidence.doc_id)
            if doc is None:
                errors.append(f"{where}: doc_id {evidence.doc_id} not in corpus")
                continue
            evidence_docs.add(evidence.doc_id)
            if not ANCHOR_MIN <= len(evidence.anchor_text) <= ANCHOR_MAX:
                errors.append(
                    f"{where}: anchor length {len(evidence.anchor_text)} "
                    f"outside [{ANCHOR_MIN}, {ANCHOR_MAX}]"
                )
            positions = _find_anchor(doc.text, evidence.anchor_text)
            if not positions:
                errors.append(f"{where}: anchor_text not found verbatim in {doc.source_path}")
                continue
            if len(positions) > 1:
                if evidence.char_start is None:
                    errors.append(
                        f"{where}: anchor occurs {len(positions)} times in "
                        f"{doc.source_path}; set char_start to disambiguate"
                    )
                    continue
                if evidence.char_start not in positions:
                    errors.append(
                        f"{where}: char_start={evidence.char_start} is not one of the "
                        f"{len(positions)} occurrence(s) {positions}"
                    )
                    continue
            elif evidence.char_start is not None and evidence.char_start != positions[0]:
                errors.append(
                    f"{where}: char_start={evidence.char_start} but anchor found at {positions[0]}"
                )

    if not MIN_QUESTIONS <= len(questions) <= MAX_QUESTIONS:
        errors.append(
            f"{len(questions)} questions present; expected {MIN_QUESTIONS}-{MAX_QUESTIONS}"
        )
    by_type = Counter(question.query_type for question in questions)
    for query_type, minimum in TARGET_COUNTS.items():
        if by_type.get(query_type, 0) < minimum:
            errors.append(
                f"{query_type.value}: {by_type.get(query_type, 0)} questions, need >= {minimum}"
            )
    if len(evidence_docs) < MIN_DISTINCT_DOCS:
        warnings.append(
            f"evidence covers {len(evidence_docs)} documents; target >= {MIN_DISTINCT_DOCS}"
        )

    seen_questions: dict[str, str] = {}
    for question in questions:
        normalised = re.sub(r"\W+", " ", question.question.lower()).strip()
        if normalised in seen_questions:
            errors.append(f"{question.qid}: duplicate wording of {seen_questions[normalised]}")
        else:
            seen_questions[normalised] = question.qid

    return errors, warnings


def _cmd_digest(args: argparse.Namespace) -> int:
    docs = load_documents(args.corpus)
    if args.doc:
        docs = [doc for doc in docs if args.doc.lower() in doc.source_path.lower()]
    pattern: re.Pattern[str] | None = None
    if args.grep:
        pattern = re.compile(args.grep, re.IGNORECASE)
        docs = [doc for doc in docs if pattern.search(doc.text) or pattern.search(doc.title)]
    if not docs:
        print("no documents matched")
        return 1
    for doc in docs[: args.limit]:
        headings = extract_headings(doc.text)
        print(f"\n{doc.doc_id}  {doc.source_path}  ({len(doc.text)} chars)")
        print(f"  title: {doc.title}")
        if headings:
            print(f"  headings: {' | '.join(headings[:8])[:300]}")
        if args.snippets:
            shown = 0
            for line in doc.text.splitlines():
                line = line.strip()
                if len(line) < 40:
                    continue
                if pattern and not pattern.search(line):
                    continue
                print(f"    > {line[:200]}")
                shown += 1
                if shown >= args.snippets:
                    break
    print(f"\n{len(docs)} matching document(s) shown: {min(len(docs), args.limit)}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    count = len(read_jsonl(args.golden)) if args.golden.exists() else 0
    errors, warnings = validate_golden(golden_path=args.golden, corpus=args.corpus)
    for warning in warnings:
        print(f"WARN  {warning}")
    for error in errors:
        print(f"ERROR {error}")
    if errors:
        print(f"\nFAIL: {len(errors)} error(s), {len(warnings)} warning(s), {count} record(s)")
        return 1
    print(f"\nOK: {count} record(s) valid, {len(warnings)} warning(s)")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    if not args.golden.exists():
        print(f"no golden dataset at {args.golden}")
        return 1
    questions = read_models(args.golden, GoldenQuestion)
    by_type = Counter(question.query_type.value for question in questions)
    evidence_docs = {e.doc_id for q in questions for e in q.evidence}
    print(f"questions: {len(questions)}")
    for name, count in sorted(by_type.items()):
        print(f"  {name:12s} {count}")
    print(f"evidence documents: {len(evidence_docs)}")
    print(f"total evidence anchors: {sum(len(q.evidence) for q in questions)}")
    multi = [q.qid for q in questions if len(q.evidence) > 1]
    print(f"multi-evidence questions: {len(multi)}")
    print(f"corpus digest: {sha256_text(''.join(sorted(evidence_docs)))[:16]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Golden-dataset digest and validator.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    sub = parser.add_subparsers(dest="command", required=True)

    digest = sub.add_parser("digest", help="list documents and headings")
    digest.add_argument("--doc", default="", help="substring filter on source_path")
    digest.add_argument("--grep", default="", help="regex filter on title/text")
    digest.add_argument("--limit", type=int, default=15)
    digest.add_argument("--snippets", type=int, default=0, help="show N matching lines")
    digest.set_defaults(func=_cmd_digest)

    validate = sub.add_parser("validate", help="validate every anchor and the composition")
    validate.set_defaults(func=_cmd_validate)

    stats = sub.add_parser("stats", help="composition summary")
    stats.set_defaults(func=_cmd_stats)

    args = parser.parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
