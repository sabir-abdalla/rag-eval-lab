"""Write the two evaluation artefacts: ``<label>_metrics.json`` and ``eval_report.md``."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from common.io import ensure_dir, stable_float, write_json
from common.types import METRIC_NAMES, QueryType
from eval.failure_pull import FailureCase
from eval.metrics import MetricSummary
from eval.ragas_runner import EvalRun, QueryResult

__all__ = [
    "EVAL_REPORT_FILENAME",
    "WORST_QUERY_LIMIT",
    "metrics_filename",
    "render_report",
    "write_reports",
]

EVAL_REPORT_FILENAME: Final[str] = "eval_report.md"

WORST_QUERY_LIMIT: Final[int] = 10

_LABEL_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def metrics_filename(label: str) -> str:
    """``<label>_metrics.json``, rejecting labels that are not a safe path component."""
    if _LABEL_RE.fullmatch(label) is None:
        raise ValueError(
            f"label {label!r} is not a safe report name: expected letters, digits, '.', "
            "'_' or '-' starting with a letter or digit"
        )
    return f"{label}_metrics.json"


def _fmt(value: float | None) -> str:
    """Fixed 4dp display value, or ``n/a`` for an undefined metric."""
    return "n/a" if value is None else f"{stable_float(value):.4f}"


def _cell(text: str) -> str:
    """Escape a free-form string for a Markdown table cell."""
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    """GitHub-flavoured Markdown table with a fixed header."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _config(run: EvalRun) -> Mapping[str, Any]:
    return run.config


def _config_value(run: EvalRun, key: str) -> str:
    value = _config(run).get(key)
    return "n/a" if value is None else _cell(str(value))


def _failure_reason(query: QueryResult) -> str:
    """The embedded diagnose ``failure_reason`` for one query, or ``unknown``."""
    evidence = query.diagnose.get("evidence")
    if isinstance(evidence, Mapping):
        reason = evidence.get("failure_reason")
        if isinstance(reason, str):
            return reason
    return "unknown"


def _severity_key(query: QueryResult) -> tuple[int, float, str]:
    """Lowest scoring first; undefined metrics last; ``qid`` breaks ties."""
    _, worst = query.worst
    return (0 if worst is not None else 1, 1.0 if worst is None else worst, query.qid)


def _overall_section(run: EvalRun) -> list[str]:
    lines = ["## Overall", ""]
    rows: list[list[str]] = []
    for metric in METRIC_NAMES:
        rows.append([metric, _fmt(run.overall.value(metric)), str(run.overall.n_questions)])
    rows.append(
        [
            "abstention_accuracy",
            _fmt(run.overall.abstention_accuracy),
            str(run.overall.n_unanswerable),
        ]
    )
    lines.extend(_table(("Metric", "Overall", "n"), rows))
    lines.append("")
    lines.append(
        "Means are taken over questions where the metric is defined; `n` counts the "
        "questions that back the value (for `abstention_accuracy`, the unanswerable ones)."
    )
    return lines


def _by_query_type_section(run: EvalRun) -> list[str]:
    lines = ["## By query type", ""]
    header = ["Query type", "n", *METRIC_NAMES, "abstention_accuracy"]
    rows: list[list[str]] = []
    for query_type in QueryType:
        summary: MetricSummary = run.by_query_type[query_type]
        row = [query_type.value, str(summary.n_questions)]
        row.extend(_fmt(summary.value(metric)) for metric in METRIC_NAMES)
        row.append(_fmt(summary.abstention_accuracy) if summary.n_unanswerable else "n/a")
        rows.append(row)
    lines.extend(_table(header, rows))
    lines.append("")
    lines.append(
        "`abstention_accuracy` is defined only for segments containing unanswerable "
        "questions (it is n/a elsewhere). All four query types are listed even when empty."
    )
    return lines


def _worst_queries_section(run: EvalRun) -> list[str]:
    lines = ["## Worst queries", ""]
    ordered = sorted(run.per_query, key=_severity_key)[:WORST_QUERY_LIMIT]
    if not ordered:
        lines.append("_No queries evaluated._")
        return lines
    header = [
        "qid",
        "query type",
        "worst metric",
        "value",
        *METRIC_NAMES,
        "stage diagnosis",
        "abstained",
    ]
    rows: list[list[str]] = []
    for query in ordered:
        worst_metric, worst_value = query.worst
        row = [
            query.qid,
            query.query_type.value,
            worst_metric if worst_metric is not None else "n/a",
            _fmt(worst_value),
        ]
        row.extend(_fmt(query.metrics.get(metric)) for metric in METRIC_NAMES)
        row.extend([_failure_reason(query), "yes" if query.abstained else "no"])
        rows.append(row)
    lines.extend(_table(header, rows))
    lines.append("")
    lines.append(f"Lowest-scoring queries only; up to {WORST_QUERY_LIMIT} are shown.")
    return lines


def _failures_section(run: EvalRun) -> list[str]:
    lines = ["## Failure clusters", ""]
    if not run.failures:
        lines.append(
            "_No cluster reached the 2-case minimum; see the JSON run for per-query diagnoses._"
        )
        return lines

    grouped: dict[str, list[FailureCase]] = {}
    for case in run.failures:
        grouped.setdefault(case.cluster, []).append(case)

    lines.extend(
        _table(
            ("Cluster", "Pattern", "Cases"),
            [
                [cluster, grouped[cluster][0].pattern, str(len(grouped[cluster]))]
                for cluster in sorted(grouped)
            ],
        )
    )
    for cluster in sorted(grouped):
        cases = grouped[cluster]
        lines.extend(["", f"### {cluster}", ""])
        lines.append(f"Pattern: `{cases[0].pattern}`.")
        lines.append("")
        lines.extend(
            _table(
                ("qid", "query type", "worst metric", "value", "stage diagnosis"),
                [
                    [
                        case.qid,
                        case.query_type.value,
                        case.worst_metric if case.worst_metric is not None else "n/a",
                        _fmt(case.worst_value),
                        case.stage_diagnosis,
                    ]
                    for case in cases
                ],
            )
        )
    lines.append("")
    lines.append(
        "Full per-case traces (diagnose blocks, retrieved ids, answer vs reference, "
        "`abstained`) are embedded in the JSON run under `failures`. For "
        "`false_confidence` and `unnecessary_abstention` the metric columns are the "
        "least-bad *defined* metric; the decisive signal is the abstention behaviour."
    )
    return lines


def render_report(eval_run: EvalRun) -> str:
    """Render the Markdown report for ``eval_run`` (pure, deterministic)."""
    lines: list[str] = [f"# Evaluation report: {_cell(eval_run.label)}", ""]
    lines.extend(
        _table(
            ("Field", "Value"),
            [
                ["run_id", _cell(eval_run.run_id)],
                ["schema_version", _cell(eval_run.schema_version)],
                ["questions", str(eval_run.overall.n_questions)],
                ["chunking_strategy", _config_value(eval_run, "chunking_strategy")],
                ["embedding_provider", _config_value(eval_run, "embedding_provider")],
                ["rerank_enabled", _config_value(eval_run, "rerank_enabled")],
                ["generated_at", _cell(eval_run.generated_at)],
            ],
        )
    )
    lines.append("")
    lines.extend(_overall_section(eval_run))
    lines.append("")
    lines.extend(_by_query_type_section(eval_run))
    lines.append("")
    lines.extend(_worst_queries_section(eval_run))
    lines.append("")
    lines.extend(_failures_section(eval_run))
    return "\n".join(lines) + "\n"


def write_reports(eval_run: EvalRun, out_dir: Path | str) -> None:
    """Write ``<label>_metrics.json`` and ``eval_report.md`` into ``out_dir``."""
    directory = ensure_dir(Path(out_dir))
    write_json(directory / metrics_filename(eval_run.label), eval_run.to_dict())
    (directory / EVAL_REPORT_FILENAME).write_text(
        render_report(eval_run), encoding="utf-8", newline="\n"
    )
