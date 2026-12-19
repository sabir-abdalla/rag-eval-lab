"""Diff two evaluation runs and render the result for iteration logs."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

from common.io import (
    ensure_dir,
    read_json,
    stable_float,
    write_json,
)
from common.types import (
    METRIC_NAMES,
    MetricName,
    QueryType,
)

__all__ = [
    "DELTA_EPSILON",
    "DIFF_SCHEMA_VERSION",
    "FAILURE_THRESHOLD",
    "QUERY_TYPES",
    "SUPPORTED_RUN_SCHEMA_VERSION",
    "AnalysisError",
    "FailureDiff",
    "MetricDelta",
    "QueryWorst",
    "Run",
    "RunMismatchError",
    "RunSchemaError",
    "diff_runs",
    "diff_to_dict",
    "load_run",
    "main",
    "to_markdown",
    "validate_run",
]

Direction = Literal["improved", "regressed", "unchanged"]
QueryStatus = Literal[
    "newly_failing",
    "newly_passing",
    "still_failing",
    "changed",
    "unchanged",
    "no_data",
]


SUPPORTED_RUN_SCHEMA_VERSION = "1.0"

DIFF_SCHEMA_VERSION = "1.0"

FAILURE_THRESHOLD = 0.5

DELTA_EPSILON = 0.01

QUERY_TYPES: tuple[QueryType, ...] = (
    QueryType.LOOKUP,
    QueryType.SYNTHESIS,
    QueryType.EXACT_TERM,
    QueryType.UNANSWERABLE,
)

_REQUIRED_TOP_LEVEL: tuple[str, ...] = (
    "schema_version",
    "overall",
    "by_query_type",
    "per_query",
)
_QID_PATTERN = re.compile(r"q\d{3}")
_REPORTED_STATUSES: tuple[QueryStatus, ...] = (
    "newly_failing",
    "newly_passing",
    "still_failing",
    "changed",
)
_FLIP_STATUSES: tuple[QueryStatus, ...] = ("newly_failing", "newly_passing")


class AnalysisError(ValueError):
    """Base class for every user-facing failure in this module."""


class RunSchemaError(AnalysisError):
    """A run file is unreadable or does not match the evaluation schema."""


class RunMismatchError(AnalysisError):
    """The two runs are individually valid but cannot be compared."""


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """The four metric values plus the question count for one segment."""

    values: Mapping[MetricName, float | None]
    n_questions: int

    def value(self, metric: MetricName) -> float | None:
        return self.values[metric]


@dataclass(frozen=True, slots=True)
class QueryRecord:
    """One ``per_query`` row, reduced to the fields the diff consumes."""

    qid: str
    query_type: QueryType
    metrics: Mapping[MetricName, float | None]


@dataclass(frozen=True, slots=True)
class Run:
    """A validated, canonically ordered evaluation run."""

    source: Path
    schema_version: str
    run_id: str | None
    label: str | None
    overall: MetricSummary
    by_query_type: Mapping[QueryType, MetricSummary]

    per_query: tuple[QueryRecord, ...]


@dataclass(frozen=True, slots=True)
class MetricDelta:
    """Before/after values for one metric in one segment."""

    metric: MetricName
    baseline: float | None
    iteration: float | None
    absolute_delta: float | None
    relative_delta: float | None
    direction: Direction

    def as_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "baseline": self.baseline,
            "iteration": self.iteration,
            "absolute_delta": self.absolute_delta,
            "relative_delta": self.relative_delta,
            "direction": self.direction,
        }


@dataclass(frozen=True, slots=True)
class QueryWorst:
    """Per-query worst metric in each run, plus the resulting state transition."""

    qid: str
    query_type: QueryType
    baseline_worst_metric: MetricName | None
    baseline_worst_value: float | None
    worst_metric: MetricName | None
    worst_value: float | None
    absolute_delta: float | None
    relative_delta: float | None
    status: QueryStatus
    flipped_within_noise: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "qid": self.qid,
            "query_type": self.query_type.value,
            "baseline_worst_metric": self.baseline_worst_metric,
            "baseline_worst_value": self.baseline_worst_value,
            "worst_metric": self.worst_metric,
            "worst_value": self.worst_value,
            "absolute_delta": self.absolute_delta,
            "relative_delta": self.relative_delta,
            "status": self.status,
            "flipped_within_noise": self.flipped_within_noise,
        }


@dataclass(frozen=True, slots=True)
class FailureDiff:
    """Deterministic, fully materialised comparison of two runs."""

    baseline_label: str | None
    iteration_label: str | None
    failure_threshold: float
    epsilon: float
    metric_delta: Mapping[MetricName, MetricDelta]
    by_query_type_delta: Mapping[QueryType, Mapping[MetricName, MetricDelta]]
    baseline_n_questions: Mapping[QueryType, int]
    iteration_n_questions: Mapping[QueryType, int]
    newly_failing: tuple[str, ...]
    newly_passing: tuple[str, ...]
    still_failing: tuple[str, ...]
    flipped_within_noise: tuple[str, ...]
    per_query: Mapping[str, QueryWorst]


def _describe(value: object) -> str:
    """Short, deterministic description of a JSON value for error messages."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return f"number {value!r}"
    if isinstance(value, str):
        return f"string {value!r}"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _require_object(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise RunSchemaError(f"{where}: expected a JSON object, got {_describe(value)}")
    return cast("Mapping[str, object]", value)


def _require_list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise RunSchemaError(f"{where}: expected a JSON array, got {_describe(value)}")
    return cast("list[object]", value)


def _require_field(mapping: Mapping[str, object], key: str, where: str) -> object:
    if key not in mapping:
        raise RunSchemaError(f"{where}: missing required field {key!r}")
    return mapping[key]


def _require_string(mapping: Mapping[str, object], key: str, where: str) -> str:
    value = _require_field(mapping, key, where)
    if not isinstance(value, str) or not value:
        raise RunSchemaError(f"{where}.{key}: expected a non-empty string, got {_describe(value)}")
    return value


def _optional_string(mapping: Mapping[str, object], key: str, where: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise RunSchemaError(f"{where}.{key}: expected a string or null, got {_describe(value)}")
    return value


def _parse_metric(value: object, where: str) -> float | None:
    """A metric is a number in ``[0, 1]`` or ``null``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RunSchemaError(
            f"{where}: expected a number in [0, 1] or null, got {_describe(value)}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise RunSchemaError(f"{where}: metric must be finite, got {number!r}")
    if number < 0.0 or number > 1.0:
        raise RunSchemaError(f"{where}: metric must be in [0, 1], got {number!r}")
    return number


def _parse_n_questions(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RunSchemaError(f"{where}: expected a non-negative integer, got {_describe(value)}")
    if value < 0:
        raise RunSchemaError(f"{where}: expected a non-negative integer, got {value!r}")
    return int(value)


def _parse_metrics_map(value: object, where: str) -> Mapping[MetricName, float | None]:
    """Parse a metrics object; all four frozen metrics are mandatory, extras ignored."""
    mapping = _require_object(value, where)
    values: dict[MetricName, float | None] = {}
    for metric in METRIC_NAMES:
        raw = _require_field(mapping, metric, where)
        values[metric] = _parse_metric(raw, f"{where}.{metric}")
    return MappingProxyType(values)


def _parse_summary(value: object, where: str) -> MetricSummary:
    mapping = _require_object(value, where)
    values = _parse_metrics_map(mapping, where)
    n_questions = _parse_n_questions(
        _require_field(mapping, "n_questions", where), f"{where}.n_questions"
    )
    return MetricSummary(values=values, n_questions=n_questions)


def validate_run(payload: object, *, source: Path) -> Run:
    """Validate a parsed run against the evaluation schema."""
    where = str(source)
    root = _require_object(payload, where)

    missing = [key for key in _REQUIRED_TOP_LEVEL if key not in root]
    if missing:
        joined = ", ".join(repr(key) for key in missing)
        raise RunSchemaError(
            f"{where}: missing required top-level key(s): {joined}"
        )

    schema_version = _require_string(root, "schema_version", where)
    if schema_version != SUPPORTED_RUN_SCHEMA_VERSION:
        raise RunSchemaError(
            f"{where}: schema_version mismatch: expected {SUPPORTED_RUN_SCHEMA_VERSION!r}, "
            f"got {schema_version!r} - refusing to diff a run from an unsupported schema"
        )

    overall = _parse_summary(root["overall"], f"{where}: overall")

    by_type_raw = _require_object(root["by_query_type"], f"{where}: by_query_type")
    expected_keys = {query_type.value for query_type in QUERY_TYPES}
    unknown = sorted(set(by_type_raw) - expected_keys)
    if unknown:
        joined = ", ".join(repr(key) for key in unknown)
        raise RunSchemaError(
            f"{where}: by_query_type has unknown key(s): {joined}; expected only "
            f"{sorted(expected_keys)!r}"
        )
    by_query_type: dict[QueryType, MetricSummary] = {}
    for query_type in QUERY_TYPES:
        key = query_type.value
        if key not in by_type_raw:
            raise RunSchemaError(
                f"{where}: by_query_type missing {key!r}; all four query types are "
                f"mandatory even at 0 questions"
            )
        by_query_type[query_type] = _parse_summary(
            by_type_raw[key], f"{where}: by_query_type.{key}"
        )

    raw_queries = _require_list(root["per_query"], f"{where}: per_query")
    records: list[QueryRecord] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_queries):
        item_where = f"{where}: per_query[{index}]"
        item = _require_object(raw, item_where)
        qid = _require_string(item, "qid", item_where)
        if _QID_PATTERN.fullmatch(qid) is None:
            raise RunSchemaError(
                f"{item_where}.qid: invalid qid {qid!r}; expected the frozen 'qNNN' form"
            )
        if qid in seen:
            raise RunSchemaError(f"{item_where}.qid: duplicate qid {qid!r}")
        seen.add(qid)

        raw_type = _require_string(item, "query_type", item_where)
        try:
            query_type = QueryType(raw_type)
        except ValueError as exc:
            allowed = ", ".join(repr(query_type.value) for query_type in QUERY_TYPES)
            raise RunSchemaError(
                f"{item_where}.query_type: unknown value {raw_type!r}; expected one of {allowed}"
            ) from exc

        metrics = _parse_metrics_map(
            _require_field(item, "metrics", item_where), f"{item_where}.metrics"
        )
        records.append(QueryRecord(qid=qid, query_type=query_type, metrics=metrics))

    return Run(
        source=source,
        schema_version=schema_version,
        run_id=_optional_string(root, "run_id", where),
        label=_optional_string(root, "label", where),
        overall=overall,
        by_query_type=MappingProxyType(by_query_type),
        per_query=tuple(sorted(records, key=lambda record: record.qid)),
    )


def load_run(path: Path) -> Run:
    """Read and validate one ``reports/*_metrics.json`` file."""
    try:
        payload = read_json(path)
    except json.JSONDecodeError as exc:
        raise RunSchemaError(f"{path}: invalid JSON: {exc}") from exc
    except FileNotFoundError as exc:
        raise RunSchemaError(f"{path}: run file not found") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise RunSchemaError(f"{path}: cannot read run file: {exc}") from exc
    return validate_run(payload, source=path)


def _direction(delta: float | None) -> Direction:
    """Sign of the (already rounded) delta; all four metrics are higher-is-better."""
    if delta is None or delta == 0.0:
        return "unchanged"
    return "improved" if delta > 0.0 else "regressed"


def _metric_delta(
    metric: MetricName, baseline: float | None, iteration: float | None
) -> MetricDelta:
    if baseline is None or iteration is None:
        return MetricDelta(
            metric=metric,
            baseline=baseline,
            iteration=iteration,
            absolute_delta=None,
            relative_delta=None,
            direction="unchanged",
        )
    delta = stable_float(iteration - baseline)
    relative = None if baseline == 0.0 else stable_float((iteration - baseline) / baseline)
    return MetricDelta(
        metric=metric,
        baseline=baseline,
        iteration=iteration,
        absolute_delta=delta,
        relative_delta=relative,
        direction=_direction(delta),
    )


def _worst_metric(
    metrics: Mapping[MetricName, float | None],
) -> tuple[MetricName | None, float | None]:
    """Lowest non-null metric; ties resolve to the earliest entry in ``METRIC_NAMES``."""
    worst_metric: MetricName | None = None
    worst_value: float | None = None
    for metric in METRIC_NAMES:
        value = metrics[metric]
        if value is None:
            continue
        if worst_value is None or value < worst_value:
            worst_metric = metric
            worst_value = value
    return worst_metric, worst_value


def _classify(
    baseline_value: float | None, iteration_value: float | None, delta: float | None
) -> QueryStatus:
    if baseline_value is None and iteration_value is None:
        return "no_data"
    if baseline_value is None or iteration_value is None:
        return "changed"
    baseline_failing = baseline_value < FAILURE_THRESHOLD
    iteration_failing = iteration_value < FAILURE_THRESHOLD
    if baseline_failing and iteration_failing:
        return "still_failing"
    if iteration_failing:
        return "newly_failing"
    if baseline_failing:
        return "newly_passing"
    if delta is not None and abs(delta) >= DELTA_EPSILON:
        return "changed"
    return "unchanged"


def _run_label(run: Run) -> str | None:
    return run.label if run.label is not None else run.run_id


def _short_list(qids: Iterable[str], *, limit: int = 10) -> str:
    ordered = sorted(qids)
    shown = ordered[:limit]
    suffix = "" if len(ordered) <= limit else f" (+{len(ordered) - limit} more)"
    return ", ".join(shown) + suffix


def diff_runs(baseline: Run, iteration: Run) -> FailureDiff:
    """Compare two validated runs."""
    baseline_by_qid = {record.qid: record for record in baseline.per_query}
    iteration_by_qid = {record.qid: record for record in iteration.per_query}
    if baseline_by_qid.keys() != iteration_by_qid.keys():
        only_baseline = set(baseline_by_qid) - set(iteration_by_qid)
        only_iteration = set(iteration_by_qid) - set(baseline_by_qid)
        parts: list[str] = []
        if only_baseline:
            parts.append(f"only in baseline: {_short_list(only_baseline)}")
        if only_iteration:
            parts.append(f"only in iteration: {_short_list(only_iteration)}")
        raise RunMismatchError(
            "per_query qid sets differ between runs ("
            + "; ".join(parts)
            + "); a diff is only defined over the same golden questions"
        )

    for qid in sorted(baseline_by_qid):
        baseline_type = baseline_by_qid[qid].query_type
        iteration_type = iteration_by_qid[qid].query_type
        if baseline_type != iteration_type:
            raise RunMismatchError(
                f"qid {qid} changed query_type between runs: "
                f"{baseline_type.value!r} -> {iteration_type.value!r}"
            )

    metric_delta: dict[MetricName, MetricDelta] = {
        metric: _metric_delta(
            metric, baseline.overall.value(metric), iteration.overall.value(metric)
        )
        for metric in METRIC_NAMES
    }

    by_query_type_delta: dict[QueryType, Mapping[MetricName, MetricDelta]] = {}
    baseline_n_questions: dict[QueryType, int] = {}
    iteration_n_questions: dict[QueryType, int] = {}
    for query_type in QUERY_TYPES:
        baseline_summary = baseline.by_query_type[query_type]
        iteration_summary = iteration.by_query_type[query_type]
        by_query_type_delta[query_type] = MappingProxyType(
            {
                metric: _metric_delta(
                    metric,
                    baseline_summary.value(metric),
                    iteration_summary.value(metric),
                )
                for metric in METRIC_NAMES
            }
        )
        baseline_n_questions[query_type] = baseline_summary.n_questions
        iteration_n_questions[query_type] = iteration_summary.n_questions

    newly_failing: list[str] = []
    newly_passing: list[str] = []
    still_failing: list[str] = []
    flipped_within_noise: list[str] = []
    per_query: dict[str, QueryWorst] = {}

    for qid in sorted(baseline_by_qid):
        baseline_record = baseline_by_qid[qid]
        iteration_record = iteration_by_qid[qid]
        baseline_metric, baseline_value = _worst_metric(baseline_record.metrics)
        iteration_metric, iteration_value = _worst_metric(iteration_record.metrics)

        if baseline_value is None or iteration_value is None:
            delta = None
            relative = None
        else:
            delta = stable_float(iteration_value - baseline_value)
            relative = (
                None
                if baseline_value == 0.0
                else stable_float((iteration_value - baseline_value) / baseline_value)
            )

        status = _classify(baseline_value, iteration_value, delta)
        flipped = status in _FLIP_STATUSES and delta is not None and abs(delta) < DELTA_EPSILON

        if status == "newly_failing":
            newly_failing.append(qid)
        elif status == "newly_passing":
            newly_passing.append(qid)
        elif status == "still_failing":
            still_failing.append(qid)
        if flipped:
            flipped_within_noise.append(qid)

        per_query[qid] = QueryWorst(
            qid=qid,
            query_type=iteration_record.query_type,
            baseline_worst_metric=baseline_metric,
            baseline_worst_value=baseline_value,
            worst_metric=iteration_metric,
            worst_value=iteration_value,
            absolute_delta=delta,
            relative_delta=relative,
            status=status,
            flipped_within_noise=flipped,
        )

    return FailureDiff(
        baseline_label=_run_label(baseline),
        iteration_label=_run_label(iteration),
        failure_threshold=FAILURE_THRESHOLD,
        epsilon=DELTA_EPSILON,
        metric_delta=MappingProxyType(metric_delta),
        by_query_type_delta=MappingProxyType(by_query_type_delta),
        baseline_n_questions=MappingProxyType(baseline_n_questions),
        iteration_n_questions=MappingProxyType(iteration_n_questions),
        newly_failing=tuple(newly_failing),
        newly_passing=tuple(newly_passing),
        still_failing=tuple(still_failing),
        flipped_within_noise=tuple(flipped_within_noise),
        per_query=MappingProxyType(per_query),
    )


def _fmt_value(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{stable_float(value):.4f}"


def _fmt_delta(value: float | None) -> str:
    if value is None:
        return "n/a"
    rounded = stable_float(value)
    if rounded == 0.0:
        return "0.0000"
    return f"{rounded:+.4f}"


def _fmt_relative(value: float | None) -> str:
    if value is None:
        return "n/a"
    rounded = stable_float(value)
    if rounded == 0.0:
        return "0.00%"
    return f"{rounded * 100:+.2f}%"


def _worst_cell(metric: MetricName | None, value: float | None) -> str:
    if metric is None or value is None:
        return "n/a"
    return f"{metric} {_fmt_value(value)}"


def _md_cell(text: str) -> str:
    """Escape text for a GitHub table cell and keep the whole artifact ASCII."""
    escaped = text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    return escaped.encode("ascii", "backslashreplace").decode("ascii")


def _markdown_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def to_markdown(diff: FailureDiff) -> str:
    """Render a diff as GitHub-flavoured markdown."""
    baseline_label = "(unlabeled)" if diff.baseline_label is None else _md_cell(diff.baseline_label)
    iteration_label = (
        "(unlabeled)" if diff.iteration_label is None else _md_cell(diff.iteration_label)
    )

    delta_header: tuple[str, ...] = (
        "Baseline",
        "Iteration",
        "Delta abs",
        "Delta rel",
        "Direction",
    )
    lines: list[str] = [
        f"# Failure diff: {baseline_label} -> {iteration_label}",
        "",
        f"Failure threshold: worst metric < {_fmt_value(diff.failure_threshold)}. "
        f"Noise epsilon: |delta| < {_fmt_value(diff.epsilon)}.",
        "delta = iteration - baseline; all four metrics are higher-is-better.",
        "",
        "## Overall",
        "",
    ]

    overall_rows: list[list[str]] = []
    for metric in METRIC_NAMES:
        delta = diff.metric_delta[metric]
        overall_rows.append(
            [
                metric,
                _fmt_value(delta.baseline),
                _fmt_value(delta.iteration),
                _fmt_delta(delta.absolute_delta),
                _fmt_relative(delta.relative_delta),
                delta.direction,
            ]
        )
    lines.extend(_markdown_table(("Metric", *delta_header), overall_rows))

    lines.extend(["", "## By query type", ""])
    type_rows: list[list[str]] = []
    for query_type in QUERY_TYPES:
        baseline_n = diff.baseline_n_questions[query_type]
        iteration_n = diff.iteration_n_questions[query_type]
        for metric in METRIC_NAMES:
            delta = diff.by_query_type_delta[query_type][metric]
            type_rows.append(
                [
                    query_type.value,
                    str(baseline_n),
                    str(iteration_n),
                    metric,
                    _fmt_value(delta.baseline),
                    _fmt_value(delta.iteration),
                    _fmt_delta(delta.absolute_delta),
                    _fmt_relative(delta.relative_delta),
                    delta.direction,
                ]
            )
    lines.extend(
        _markdown_table(
            ("Query type", "n (baseline)", "n (iteration)", "Metric", *delta_header),
            type_rows,
        )
    )

    lines.extend(["", "## Queries that changed", ""])
    query_rows: list[list[str]] = []
    for qid in sorted(diff.per_query):
        entry = diff.per_query[qid]
        if entry.status not in _REPORTED_STATUSES:
            continue
        status = entry.status + (" (within noise)" if entry.flipped_within_noise else "")
        query_rows.append(
            [
                entry.qid,
                entry.query_type.value,
                status,
                _worst_cell(entry.baseline_worst_metric, entry.baseline_worst_value),
                _worst_cell(entry.worst_metric, entry.worst_value),
                _fmt_delta(entry.absolute_delta),
                _fmt_relative(entry.relative_delta),
            ]
        )
    if query_rows:
        lines.extend(
            _markdown_table(
                (
                    "Qid",
                    "Query type",
                    "Status",
                    "Baseline worst",
                    "Iteration worst",
                    "Delta abs",
                    "Delta rel",
                ),
                query_rows,
            )
        )
    else:
        lines.append("_No queries changed._")

    return "\n".join(lines) + "\n"


def diff_to_dict(diff: FailureDiff) -> dict[str, object]:
    """JSON-able, canonically ordered form of a diff (written with ``common.io.write_json``)."""
    return {
        "diff_schema_version": DIFF_SCHEMA_VERSION,
        "baseline_label": diff.baseline_label,
        "iteration_label": diff.iteration_label,
        "failure_threshold": diff.failure_threshold,
        "epsilon": diff.epsilon,
        "metric_delta": {metric: diff.metric_delta[metric].as_dict() for metric in METRIC_NAMES},
        "by_query_type_delta": {
            query_type.value: {
                metric: diff.by_query_type_delta[query_type][metric].as_dict()
                for metric in METRIC_NAMES
            }
            for query_type in QUERY_TYPES
        },
        "baseline_n_questions_by_query_type": {
            query_type.value: diff.baseline_n_questions[query_type] for query_type in QUERY_TYPES
        },
        "iteration_n_questions_by_query_type": {
            query_type.value: diff.iteration_n_questions[query_type] for query_type in QUERY_TYPES
        },
        "newly_failing": list(diff.newly_failing),
        "newly_passing": list(diff.newly_passing),
        "still_failing": list(diff.still_failing),
        "flipped_within_noise": list(diff.flipped_within_noise),
        "per_query": {qid: diff.per_query[qid].as_dict() for qid in sorted(diff.per_query)},
    }


EXIT_OK = 0
EXIT_ERROR = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.analyze_failures",
        description=(
            "Diff two evaluation runs matching the evaluation schema and write an "
            "iteration-log table on stdout (or --out) plus an optional JSON diff."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Read-only with respect to the repository: writes only the explicit --out "
            "and --json paths, and refuses to overwrite an input run."
        ),
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="baseline run JSON, e.g. reports/baseline_metrics.json",
    )
    parser.add_argument(
        "--iteration",
        type=Path,
        required=True,
        help="iteration run JSON, e.g. reports/iteration2_metrics.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="markdown output path; omitted means stdout",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        dest="json_path",
        help="optional machine-readable diff output path",
    )
    return parser


def _report_error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return EXIT_ERROR


def _check_output_paths(
    baseline: Path,
    iteration: Path,
    out: Path | None,
    json_path: Path | None,
) -> str | None:
    """Reject output paths that would clobber an input run or each other."""
    inputs = {baseline.resolve(), iteration.resolve()}
    seen: dict[Path, str] = {}
    candidates: tuple[tuple[str, Path | None], ...] = (("--out", out), ("--json", json_path))
    for flag, path in candidates:
        if path is None:
            continue
        resolved = path.resolve()
        if resolved in inputs:
            return f"{flag} path {path} is also an input run; refusing to overwrite it"
        if resolved in seen:
            return f"{flag} and {seen[resolved]} resolve to the same output path {path}"
        seen[resolved] = flag
    return None


def _write_markdown(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns a process exit code instead of calling ``sys.exit``."""
    args = build_parser().parse_args(argv)

    baseline_path: Path = args.baseline
    iteration_path: Path = args.iteration
    out_path: Path | None = args.out
    json_path: Path | None = args.json_path

    problem = _check_output_paths(baseline_path, iteration_path, out_path, json_path)
    if problem is not None:
        return _report_error(problem)

    try:
        diff = diff_runs(load_run(baseline_path), load_run(iteration_path))
    except AnalysisError as exc:
        return _report_error(str(exc))

    try:
        if out_path is None:
            sys.stdout.write(to_markdown(diff))
        else:
            _write_markdown(out_path, to_markdown(diff))
        if json_path is not None:
            write_json(json_path, diff_to_dict(diff))
    except OSError as exc:
        return _report_error(f"cannot write output: {exc}")

    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
