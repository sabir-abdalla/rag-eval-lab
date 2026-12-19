"""Tests for ``scripts/analyze_failures.py`` against the evaluation schema."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from scripts.analyze_failures import (
    DELTA_EPSILON,
    FAILURE_THRESHOLD,
    FailureDiff,
    RunMismatchError,
    diff_runs,
    load_run,
    main,
    to_markdown,
)

from common.io import read_json, write_json
from common.types import METRIC_NAMES, QueryType

_DEFAULT = 0.8


def _metrics(**overrides: float | None) -> dict[str, float | None]:
    values: dict[str, float | None] = dict.fromkeys(METRIC_NAMES, _DEFAULT)
    values.update(overrides)
    return values


def _null_metrics() -> dict[str, float | None]:
    return dict.fromkeys(METRIC_NAMES, None)


def _query(qid: str, query_type: str, **overrides: float | None) -> dict[str, Any]:
    return {
        "qid": qid,
        "query_type": query_type,
        "question": f"Question {qid}?",
        "answer": "synthetic answer",
        "reference_answer": "synthetic reference",
        "abstained": False,
        "metrics": _metrics(**overrides),
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _segment(rows: list[dict[str, Any]], query_type: str | None = None) -> dict[str, Any]:
    subset = (
        rows if query_type is None else [row for row in rows if row["query_type"] == query_type]
    )
    summary: dict[str, Any] = {}
    for metric in METRIC_NAMES:
        numbers = [row["metrics"][metric] for row in subset if row["metrics"][metric] is not None]
        summary[metric] = _mean(numbers)
    summary["n_questions"] = len(subset)
    return summary


def _payload(
    per_query: list[dict[str, Any]],
    *,
    overall: dict[str, Any] | None = None,
    by_query_type: dict[str, dict[str, Any]] | None = None,
    schema_version: str = "1.0",
    label: str = "synthetic",
) -> dict[str, Any]:
    if by_query_type is None:
        by_query_type = {
            query_type.value: _segment(per_query, query_type.value) for query_type in QueryType
        }
    if overall is not None and "n_questions" not in overall:
        overall = {**overall, "n_questions": len(per_query)}
    return {
        "schema_version": schema_version,
        "run_id": f"pipeline.42.{label}",
        "label": label,
        "config": {"seed": 42, "chunking_strategy": "recursive"},
        "overall": _segment(per_query) if overall is None else overall,
        "by_query_type": by_query_type,
        "per_query": per_query,
        "failures": [],
        "generated_at": "2026-12-11T00:00:00Z",
    }


def _write(tmp_path: Path, name: str, payload: dict[str, Any]) -> Path:
    path = tmp_path / name
    write_json(path, payload)
    return path


def _diff(tmp_path: Path, baseline: dict[str, Any], iteration: dict[str, Any]) -> FailureDiff:
    baseline_path = _write(tmp_path, "baseline.json", baseline)
    iteration_path = _write(tmp_path, "iteration.json", iteration)
    return diff_runs(load_run(baseline_path), load_run(iteration_path))


def test_overall_metric_delta_direction_and_relative(tmp_path: Path) -> None:
    per_query = [_query("q001", "lookup")]
    baseline = _payload(
        per_query,
        overall=_metrics(
            faithfulness=0.6,
            answer_relevancy=0.5,
            context_precision=0.7,
            context_recall=0.4,
        ),
    )
    iteration = _payload(
        per_query,
        overall=_metrics(
            faithfulness=0.7,
            answer_relevancy=0.4,
            context_precision=0.7,
            context_recall=0.5,
        ),
    )

    diff = _diff(tmp_path, baseline, iteration)

    assert tuple(diff.metric_delta) == METRIC_NAMES

    faithfulness = diff.metric_delta["faithfulness"]
    assert faithfulness.baseline == pytest.approx(0.6)
    assert faithfulness.iteration == pytest.approx(0.7)
    assert faithfulness.absolute_delta == pytest.approx(0.1)
    assert faithfulness.relative_delta == pytest.approx(0.1 / 0.6, abs=1e-6)
    assert faithfulness.direction == "improved"

    assert diff.metric_delta["answer_relevancy"].direction == "regressed"
    assert diff.metric_delta["answer_relevancy"].absolute_delta == pytest.approx(-0.1)

    unchanged = diff.metric_delta["context_precision"]
    assert unchanged.absolute_delta == 0.0
    assert unchanged.relative_delta == 0.0
    assert unchanged.direction == "unchanged"


def test_relative_delta_is_none_when_baseline_is_zero(tmp_path: Path) -> None:
    per_query = [_query("q001", "lookup")]
    baseline = _payload(
        per_query,
        overall=_metrics(
            faithfulness=0.0,
            answer_relevancy=0.5,
            context_precision=0.5,
            context_recall=0.5,
        ),
    )
    iteration = _payload(
        per_query,
        overall=_metrics(
            faithfulness=0.3,
            answer_relevancy=0.5,
            context_precision=0.5,
            context_recall=0.5,
        ),
    )

    diff = _diff(tmp_path, baseline, iteration)
    faithfulness = diff.metric_delta["faithfulness"]

    assert faithfulness.absolute_delta == pytest.approx(0.3)
    assert faithfulness.relative_delta is None
    assert faithfulness.direction == "improved"


def test_by_query_type_deltas_present_for_all_four_types_including_zero_question(
    tmp_path: Path,
) -> None:
    baseline = _payload([_query("q001", "lookup", faithfulness=0.6)])
    iteration = _payload([_query("q001", "lookup", faithfulness=0.7)])

    diff = _diff(tmp_path, baseline, iteration)

    assert tuple(diff.by_query_type_delta) == tuple(QueryType)
    for query_type in QueryType:
        assert tuple(diff.by_query_type_delta[query_type]) == METRIC_NAMES

    lookup = diff.by_query_type_delta[QueryType.LOOKUP]
    assert lookup["faithfulness"].baseline == pytest.approx(0.6)
    assert lookup["faithfulness"].iteration == pytest.approx(0.7)
    assert lookup["faithfulness"].direction == "improved"

    empty = diff.by_query_type_delta[QueryType.UNANSWERABLE]
    for metric in METRIC_NAMES:
        delta = empty[metric]
        assert delta.baseline is None
        assert delta.iteration is None
        assert delta.absolute_delta is None
        assert delta.relative_delta is None
        assert delta.direction == "unchanged"

    assert diff.baseline_n_questions[QueryType.LOOKUP] == 1
    assert diff.iteration_n_questions[QueryType.LOOKUP] == 1
    assert diff.baseline_n_questions[QueryType.UNANSWERABLE] == 0
    assert diff.iteration_n_questions[QueryType.UNANSWERABLE] == 0


def test_newly_failing_newly_passing_still_failing_and_changed(tmp_path: Path) -> None:
    baseline = _payload(
        [
            _query("q001", "lookup"),
            _query(
                "q002",
                "lookup",
                faithfulness=0.3,
                answer_relevancy=0.3,
                context_precision=0.3,
                context_recall=0.3,
            ),
            _query(
                "q003",
                "exact_term",
                faithfulness=0.2,
                answer_relevancy=0.2,
                context_precision=0.2,
                context_recall=0.2,
            ),
            _query(
                "q004",
                "synthesis",
                faithfulness=0.9,
                answer_relevancy=0.9,
                context_precision=0.9,
                context_recall=0.9,
            ),
        ]
    )
    iteration = _payload(
        [
            _query("q001", "lookup", context_recall=0.3),
            _query("q002", "lookup"),
            _query(
                "q003",
                "exact_term",
                faithfulness=0.25,
                answer_relevancy=0.25,
                context_precision=0.25,
                context_recall=0.25,
            ),
            _query(
                "q004",
                "synthesis",
                faithfulness=0.9,
                answer_relevancy=0.9,
                context_precision=0.88,
                context_recall=0.9,
            ),
        ]
    )

    diff = _diff(tmp_path, baseline, iteration)

    assert diff.newly_failing == ("q001",)
    assert diff.newly_passing == ("q002",)
    assert diff.still_failing == ("q003",)
    assert diff.flipped_within_noise == ()

    regressed = diff.per_query["q001"]
    assert regressed.baseline_worst_metric == "faithfulness"
    assert regressed.baseline_worst_value == pytest.approx(0.8)
    assert regressed.worst_metric == "context_recall"
    assert regressed.worst_value == pytest.approx(0.3)
    assert regressed.absolute_delta == pytest.approx(-0.5)
    assert regressed.relative_delta == pytest.approx(-0.5 / 0.8, abs=1e-6)
    assert regressed.status == "newly_failing"

    improved = diff.per_query["q002"]
    assert improved.status == "newly_passing"
    assert improved.absolute_delta == pytest.approx(0.5)
    assert improved.worst_metric == "faithfulness"

    assert diff.per_query["q003"].status == "still_failing"
    assert diff.per_query["q004"].status == "changed"
    assert diff.per_query["q004"].absolute_delta == pytest.approx(-0.02)


def test_threshold_straddle_inside_epsilon_is_flagged_as_noise(tmp_path: Path) -> None:
    just_passing = FAILURE_THRESHOLD + 0.001
    just_failing = FAILURE_THRESHOLD - 0.001
    baseline = _payload(
        [
            _query("q001", "lookup", **dict.fromkeys(METRIC_NAMES, just_passing)),
            _query("q002", "lookup"),
            _query("q003", "lookup", **dict.fromkeys(METRIC_NAMES, FAILURE_THRESHOLD)),
        ]
    )
    iteration = _payload(
        [
            _query("q001", "lookup", **dict.fromkeys(METRIC_NAMES, just_failing)),
            _query(
                "q002",
                "lookup",
                faithfulness=0.3,
                answer_relevancy=0.3,
                context_precision=0.3,
                context_recall=0.3,
            ),
            _query("q003", "lookup", **dict.fromkeys(METRIC_NAMES, just_failing)),
        ]
    )

    diff = _diff(tmp_path, baseline, iteration)

    assert diff.newly_failing == ("q001", "q002", "q003")
    assert "q001" in diff.flipped_within_noise
    assert "q003" in diff.flipped_within_noise
    assert "q002" not in diff.flipped_within_noise

    assert abs(diff.per_query["q001"].absolute_delta or 0.0) < DELTA_EPSILON
    assert diff.per_query["q001"].flipped_within_noise is True
    assert diff.per_query["q002"].flipped_within_noise is False

    assert diff.per_query["q003"].baseline_worst_value == pytest.approx(FAILURE_THRESHOLD)


def test_tie_break_is_canonical_metric_order(tmp_path: Path) -> None:
    per_query = [_query("q001", "lookup", **dict.fromkeys(METRIC_NAMES, 0.5))]
    diff = _diff(tmp_path, _payload(per_query), _payload(per_query))

    entry = diff.per_query["q001"]
    assert entry.baseline_worst_metric == "faithfulness"
    assert entry.worst_metric == "faithfulness"
    assert entry.status == "unchanged"


def test_null_metrics_are_handled_without_crashing(tmp_path: Path) -> None:
    null_row = {
        **_query("q001", "unanswerable"),
        "metrics": _null_metrics(),
    }
    baseline = _payload([null_row])
    iteration = _payload([null_row])

    diff = _diff(tmp_path, baseline, iteration)

    assert diff.newly_failing == ()
    assert diff.newly_passing == ()
    assert diff.still_failing == ()
    entry = diff.per_query["q001"]
    assert entry.status == "no_data"
    assert entry.baseline_worst_metric is None
    assert entry.worst_metric is None
    assert entry.absolute_delta is None
    assert entry.relative_delta is None

    assert diff.metric_delta["faithfulness"].baseline is None
    assert diff.metric_delta["faithfulness"].iteration is None
    assert diff.metric_delta["faithfulness"].direction == "unchanged"

    markdown = to_markdown(diff)
    assert "| q001 |" not in markdown
    assert "n/a" in markdown


def test_metric_going_null_is_reported_as_changed_not_as_passing(tmp_path: Path) -> None:
    baseline = _payload([_query("q001", "lookup")])
    null_row = {**_query("q001", "lookup"), "metrics": _null_metrics()}
    iteration = _payload([null_row])

    diff = _diff(tmp_path, baseline, iteration)

    entry = diff.per_query["q001"]
    assert entry.status == "changed"
    assert entry.absolute_delta is None
    assert diff.newly_passing == ()
    assert diff.newly_failing == ()


def test_schema_version_mismatch_exits_non_zero_with_specific_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline_path = _write(tmp_path, "baseline.json", _payload([]))
    iteration_path = _write(tmp_path, "iteration.json", _payload([], schema_version="2.0"))

    code = main(["--baseline", str(baseline_path), "--iteration", str(iteration_path)])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert "schema_version mismatch" in captured.err
    assert "expected '1.0'" in captured.err
    assert "'2.0'" in captured.err
    assert str(iteration_path) in captured.err


def test_missing_top_level_key_exits_non_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _payload([])
    del payload["per_query"]
    baseline_path = _write(tmp_path, "baseline.json", payload)
    iteration_path = _write(tmp_path, "iteration.json", _payload([]))

    code = main(["--baseline", str(baseline_path), "--iteration", str(iteration_path)])

    captured = capsys.readouterr()
    assert code == 2
    assert "missing required top-level key" in captured.err
    assert "per_query" in captured.err


def test_mistyped_metric_exits_non_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = _payload([_query("q001", "lookup")])
    payload["overall"]["faithfulness"] = "high"  # type: ignore[index]
    baseline_path = _write(tmp_path, "baseline.json", payload)
    iteration_path = _write(tmp_path, "iteration.json", _payload([_query("q001", "lookup")]))

    code = main(["--baseline", str(baseline_path), "--iteration", str(iteration_path)])

    captured = capsys.readouterr()
    assert code == 2
    assert "overall.faithfulness" in captured.err
    assert "expected a number" in captured.err


def test_qid_set_mismatch_is_an_explicit_error(tmp_path: Path) -> None:
    baseline_path = _write(tmp_path, "baseline.json", _payload([_query("q001", "lookup")]))
    iteration_path = _write(tmp_path, "iteration.json", _payload([_query("q002", "lookup")]))

    with pytest.raises(RunMismatchError, match="qid sets differ"):
        diff_runs(load_run(baseline_path), load_run(iteration_path))


def test_query_type_change_is_an_explicit_error(tmp_path: Path) -> None:
    baseline_path = _write(tmp_path, "baseline.json", _payload([_query("q001", "lookup")]))
    iteration_path = _write(tmp_path, "iteration.json", _payload([_query("q001", "synthesis")]))

    with pytest.raises(RunMismatchError, match="changed query_type"):
        diff_runs(load_run(baseline_path), load_run(iteration_path))


def test_cli_defaults_to_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline_path = _write(tmp_path, "baseline.json", _payload([_query("q001", "lookup")]))
    iteration_path = _write(
        tmp_path,
        "iteration.json",
        _payload([_query("q001", "lookup", context_recall=0.3)]),
    )

    code = main(["--baseline", str(baseline_path), "--iteration", str(iteration_path)])

    captured = capsys.readouterr()
    expected = to_markdown(diff_runs(load_run(baseline_path), load_run(iteration_path)))
    assert code == 0
    assert captured.err == ""
    assert captured.out == expected
    assert {path.name for path in tmp_path.iterdir()} == {"baseline.json", "iteration.json"}


def test_cli_writes_only_explicit_paths_and_json_is_sorted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    baseline_path = _write(runs, "baseline.json", _payload([_query("q001", "lookup")]))
    iteration_path = _write(
        runs,
        "iteration.json",
        _payload([_query("q001", "lookup", context_recall=0.3)]),
    )
    out_path = tmp_path / "diff.md"
    json_path = tmp_path / "diff.json"

    code = main(
        [
            "--baseline",
            str(baseline_path),
            "--iteration",
            str(iteration_path),
            "--out",
            str(out_path),
            "--json",
            str(json_path),
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == ""
    assert captured.err == ""
    diff = diff_runs(load_run(baseline_path), load_run(iteration_path))
    assert out_path.read_text(encoding="utf-8") == to_markdown(diff)
    payload = read_json(json_path)
    assert payload["diff_schema_version"] == "1.0"
    assert payload["newly_failing"] == ["q001"]
    assert payload["per_query"]["q001"]["worst_metric"] == "context_recall"
    assert set(payload["metric_delta"]) == set(METRIC_NAMES)

    assert not (tmp_path / "reports").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "diff.json",
        "diff.md",
        "runs",
    ]


def test_cli_refuses_to_overwrite_an_input_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline_path = _write(tmp_path, "baseline.json", _payload([_query("q001", "lookup")]))
    iteration_path = _write(tmp_path, "iteration.json", _payload([_query("q001", "lookup")]))
    before = baseline_path.read_text(encoding="utf-8")

    code = main(
        [
            "--baseline",
            str(baseline_path),
            "--iteration",
            str(iteration_path),
            "--out",
            str(baseline_path),
        ]
    )

    captured = capsys.readouterr()
    assert code == 2
    assert "refusing to overwrite" in captured.err
    assert baseline_path.read_text(encoding="utf-8") == before


def test_markdown_is_byte_identical_for_identical_input(tmp_path: Path) -> None:
    baseline_path = _write(
        tmp_path,
        "baseline.json",
        _payload([_query("q001", "lookup"), _query("q002", "synthesis", context_recall=0.2)]),
    )
    iteration_path = _write(
        tmp_path,
        "iteration.json",
        _payload([_query("q001", "lookup", context_recall=0.3), _query("q002", "synthesis")]),
    )

    first = to_markdown(diff_runs(load_run(baseline_path), load_run(iteration_path)))
    second = to_markdown(diff_runs(load_run(baseline_path), load_run(iteration_path)))
    third = to_markdown(diff_runs(load_run(baseline_path), load_run(iteration_path)))

    assert first == second == third
    assert "2026-" not in first


def test_newly_failing_output_is_sorted_by_qid(tmp_path: Path) -> None:
    baseline = _payload(
        [
            _query("q003", "lookup", **dict.fromkeys(METRIC_NAMES, 0.9)),
            _query("q001", "lookup", **dict.fromkeys(METRIC_NAMES, 0.9)),
            _query("q002", "lookup", **dict.fromkeys(METRIC_NAMES, 0.9)),
        ]
    )
    iteration = _payload(
        [
            _query("q003", "lookup", **dict.fromkeys(METRIC_NAMES, 0.1)),
            _query("q001", "lookup", **dict.fromkeys(METRIC_NAMES, 0.1)),
            _query("q002", "lookup", **dict.fromkeys(METRIC_NAMES, 0.1)),
        ]
    )

    diff = _diff(tmp_path, baseline, iteration)
    assert diff.newly_failing == ("q001", "q002", "q003")

    markdown = to_markdown(diff)
    assert markdown.index("| q001 |") < markdown.index("| q002 |") < markdown.index("| q003 |")


def test_markdown_table_order_is_canonical(tmp_path: Path) -> None:
    baseline = _payload(
        [
            _query("q001", "lookup", **dict.fromkeys(METRIC_NAMES, 0.9)),
            _query("q002", "synthesis", **dict.fromkeys(METRIC_NAMES, 0.9)),
        ]
    )
    iteration = _payload(
        [
            _query("q001", "lookup", **dict.fromkeys(METRIC_NAMES, 0.1)),
            _query("q002", "synthesis", **dict.fromkeys(METRIC_NAMES, 0.1)),
        ]
    )

    markdown = to_markdown(_diff(tmp_path, baseline, iteration))

    metric_positions = [markdown.index(f"| {metric} |") for metric in METRIC_NAMES]
    assert metric_positions == sorted(metric_positions)

    type_positions = [markdown.index(f"| {query_type.value} |") for query_type in QueryType]
    assert type_positions == sorted(type_positions)


def test_markdown_is_ascii_even_with_non_ascii_labels(tmp_path: Path) -> None:
    payload = _payload([_query("q001", "lookup")])
    payload["label"] = "base\u2192|line\nbreak"
    markdown = to_markdown(_diff(tmp_path, payload, payload))

    assert markdown.isascii()
    assert "\\u2192" in markdown
    assert "\\|" in markdown
    assert "line break" in markdown


def test_markdown_reports_no_changes(tmp_path: Path) -> None:
    payload = _payload([_query("q001", "lookup")])
    markdown = to_markdown(_diff(tmp_path, payload, payload))

    assert "## Queries that changed" in markdown
    assert "_No queries changed._" in markdown
    assert "| q001 |" not in markdown
