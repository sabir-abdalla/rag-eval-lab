"""Corpus ingestion: raw files -> validated :class:`common.types.Document` objects."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Sequence
from pathlib import Path

from common.io import write_models
from common.text import extract_headings, first_h1, normalize_text
from common.types import Document, make_doc_id, sha256_text
from llm.tokenizer import count_tokens

__all__ = ["FORMAT_BY_SUFFIX", "load_corpus", "write_documents"]

FORMAT_BY_SUFFIX: dict[str, str] = {".md": "markdown", ".py": "python"}

_FENCE_OPENERS: tuple[str, ...] = ("```", "~~~")
_HEADING_ATTRIBUTES = re.compile(r"\s*\{[^{}]*\}\s*$")


def _iter_corpus_files(root: Path) -> Iterator[Path]:
    """Yield corpus files in a deterministic (POSIX-relpath sorted) order."""
    candidates = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in FORMAT_BY_SUFFIX
    ]
    yield from sorted(candidates, key=lambda p: p.relative_to(root).as_posix())


def _mask_fenced_code(text: str) -> str:
    """Replace fenced code block lines with blank lines, preserving offsets/line count."""
    masked: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        stripped = line.strip()
        opener = next((marker for marker in _FENCE_OPENERS if stripped.startswith(marker)), None)
        if fence is None:
            if opener is not None:
                fence = opener
                masked.append("")
                continue
            masked.append(line)
            continue

        if stripped.startswith(fence):
            fence = None
        masked.append("")
    return "\n".join(masked)


def _clean_heading(title: str) -> str:
    """Strip MkDocs attribute blocks such as ``Title { #anchor }`` from a heading."""
    return _HEADING_ATTRIBUTES.sub("", title).strip()


def _markdown_description(text: str, stem: str) -> tuple[str, list[str]]:
    """Title and heading titles for a Markdown page (fence-aware)."""
    masked = _mask_fenced_code(text)
    headings = [cleaned for title in extract_headings(masked) if (cleaned := _clean_heading(title))]
    first = first_h1(masked)
    title = _clean_heading(first) if first is not None else ""
    return (title or stem), headings


def _python_description(text: str, stem: str) -> tuple[str, list[str]]:
    """Title and structural heading names for a Python example."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return stem, []
    headings: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            headings.append(node.name)
    docstring = ast.get_docstring(tree, clean=True) or ""
    first_line = next((line.strip() for line in docstring.splitlines() if line.strip()), "")
    return (first_line or stem), headings


def _describe(fmt: str, text: str, stem: str) -> tuple[str, list[str]]:
    if fmt == "markdown":
        return _markdown_description(text, stem)
    if fmt == "python":
        return _python_description(text, stem)
    raise ValueError(f"unsupported corpus format: {fmt!r}")


def load_corpus(root: Path) -> list[Document]:
    """Load every ``.md``/``.py`` file under ``root`` into a validated Document list."""
    corpus_root = Path(root)
    if not corpus_root.is_dir():
        raise FileNotFoundError(f"corpus root does not exist or is not a directory: {corpus_root}")

    documents: list[Document] = []
    by_source_path: dict[str, str] = {}
    by_doc_id: dict[str, str] = {}
    for path in _iter_corpus_files(corpus_root):
        source_path = path.relative_to(corpus_root).as_posix()
        text = normalize_text(path.read_text(encoding="utf-8"))
        if not text.strip():
            raise ValueError(f"{source_path}: empty after normalisation; refusing to ingest it")
        fmt = FORMAT_BY_SUFFIX[path.suffix.lower()]
        title, headings = _describe(fmt, text, path.stem)
        doc_id = make_doc_id(source_path)
        previous = by_source_path.get(source_path)
        if previous is not None:  # pragma: no cover - filesystem cannot yield duplicates
            raise ValueError(f"duplicate source_path {source_path!r} ({previous} and {doc_id})")
        if doc_id in by_doc_id:  # pragma: no cover - 48-bit collision guard
            raise ValueError(
                f"doc_id collision {doc_id}: {by_doc_id[doc_id]!r} and {source_path!r}"
            )
        by_source_path[source_path] = doc_id
        by_doc_id[doc_id] = source_path
        documents.append(
            Document(
                doc_id=doc_id,
                source_path=source_path,
                title=title,
                text=text,
                char_count=len(text),
                token_count=count_tokens(text),
                content_sha256=sha256_text(text),
                metadata={
                    "format": fmt,
                    "section_count": len(headings),
                    "headings": headings,
                },
            )
        )

    documents.sort(key=lambda document: document.doc_id)
    return documents


def write_documents(docs: Sequence[Document], path: Path) -> int:
    """Write documents as canonical JSONL (one object per line, sorted by ``doc_id``)."""
    ordered = sorted(docs, key=lambda document: document.doc_id)
    seen: set[str] = set()
    for document in ordered:
        if document.doc_id in seen:
            raise ValueError(f"duplicate doc_id in output: {document.doc_id}")
        seen.add(document.doc_id)
    return write_models(Path(path), ordered)
