"""Deterministic serialization helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

__all__ = [
    "canonical_hash",
    "ensure_dir",
    "read_json",
    "read_jsonl",
    "read_models",
    "stable_float",
    "write_json",
    "write_jsonl",
    "write_models",
]

FLOAT_PRECISION = 6


def stable_float(value: float) -> float:
    """Round to 6dp, and collapse ``-0.0`` to ``0.0`` so byte comparison is stable."""
    rounded = round(float(value), FLOAT_PRECISION)
    return 0.0 if rounded == 0.0 else rounded


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Mapping[str, Any] | list[Any]) -> None:
    """Write canonical JSON: sorted keys, 2-space indent, trailing newline, LF."""
    ensure_dir(path.parent)
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write one compact object per line; returns the number of rows written."""
    ensure_dir(path.parent)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False))
            handle.write("\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"{path}:{lineno}: expected a JSON object")
            rows.append(parsed)
    return rows


def write_models(path: Path, models: Iterable[BaseModel]) -> int:
    return write_jsonl(path, (m.model_dump(mode="json") for m in models))


def read_models(path: Path, model: type[T]) -> list[T]:
    """Read a JSONL file into validated models, with the line number on failure."""
    results: list[T] = []
    for index, row in enumerate(read_jsonl(path), start=1):
        try:
            results.append(model.model_validate(row))
        except Exception as exc:
            raise ValueError(f"{path}: record {index}: {exc}") from exc
    return results


def canonical_hash(payload: Mapping[str, Any]) -> str:
    """Stable content hash of a JSON-able mapping (used for ``run_id``)."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
