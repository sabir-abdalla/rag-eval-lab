"""Tests for cost/latency instrumentation (``src/obs``)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import pytest

from common.config import REPO_ROOT
from common.io import read_json, write_json
from common.types import METRIC_NAMES
from obs.aggregate import aggregate
from obs.cost import (
    CostBreakdown,
    Pricing,
    TokenUsage,
    UnknownModelError,
    estimate_cost,
    load_pricing,
    round_money,
)
from obs.timer import StageTimer, Stopwatch, percentile, timed
from obs.tradeoff import main as tradeoff_main

PRICING_PATH: Final[Path] = REPO_ROOT / "config" / "pricing.json"
PRICING_PATH_STR: Final[str] = str(PRICING_PATH)


_DEFAULT_QUALITY: Final[dict[str, float]] = {
    "faithfulness": 0.6,
    "answer_relevancy": 0.7,
    "context_precision": 0.5,
    "context_recall": 0.5,
}


def _entry(
    qid: str,
    query_type: str,
    *,
    latency: Mapping[str, float | None] | None,
    cost: Mapping[str, float | None] | None,
    tokens: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "qid": qid,
        "query_type": query_type,
        "question": f"question for {qid}",
        "latency_ms": latency,
        "cost_usd": cost,
    }
    if tokens is not None:
        entry["token_usage"] = dict(tokens)
    return entry


def _eval_run(
    entries: Sequence[Mapping[str, Any]],
    *,
    label: str = "baseline",
    rerank_enabled: bool = True,
    overall: Mapping[str, float | None] | None = None,
) -> dict[str, Any]:
    quality: dict[str, float | None] = dict(_DEFAULT_QUALITY)
    if overall is not None:
        quality = dict(overall)
    quality.setdefault("n_questions", len(entries))
    return {
        "schema_version": "1.0",
        "run_id": f"test.{label}",
        "label": label,
        "config": {
            "seed": 42,
            "rerank_enabled": rerank_enabled,
            "embedding_provider": "hashing",
        },
        "overall": quality,
        "per_query": list(entries),
    }


def _null_tolerant_run() -> dict[str, Any]:
    """Five queries: two null-timed, one null-staged, one derived total."""
    entries = [
        _entry(
            "q001",
            "lookup",
            latency={
                "embed": 2.0,
                "retrieve": 1.0,
                "rerank": 2.0,
                "generate": 1.0,
                "total": 6.0,
            },
            cost={"embedding": 0.0, "input": 0.001, "output": 0.002, "total": 0.003},
            tokens={
                "input_tokens": 100,
                "output_tokens": 20,
                "embedding_tokens": 50,
                "rerank_pairs": 10,
            },
        ),
        _entry(
            "q002",
            "synthesis",
            latency={
                "embed": 4.0,
                "retrieve": 2.0,
                "rerank": 0.0,
                "generate": 2.0,
                "total": 8.0,
            },
            cost={"embedding": 0.0, "input": 0.002, "output": 0.003, "total": 0.005},
            tokens={
                "input_tokens": 200,
                "output_tokens": 40,
                "embedding_tokens": 100,
                "rerank_pairs": 20,
            },
        ),
        _entry("q003", "synthesis", latency=None, cost=None),
        _entry(
            "q004",
            "exact_term",
            latency={
                "embed": None,
                "retrieve": None,
                "rerank": None,
                "generate": None,
                "total": None,
            },
            cost={"embedding": None, "input": None, "output": None, "total": None},
        ),
        _entry(
            "q005",
            "unanswerable",
            latency={"embed": 1.0, "retrieve": 1.0, "rerank": None, "generate": 1.0},
            cost={"embedding": 0.0, "input": 0.0, "output": 0.0, "total": 0.0},
        ),
    ]
    return _eval_run(entries)


def _run_with_constant_totals(
    *,
    label: str,
    quality: Mapping[str, float | None],
    total_ms: float,
    cost_usd: float,
    tokens: Mapping[str, int] | None = None,
    rerank_enabled: bool = True,
) -> dict[str, Any]:
    entries = [
        _entry(
            f"q{index:03d}",
            query_type,
            latency={
                "embed": total_ms * 0.5,
                "retrieve": total_ms * 0.2,
                "rerank": total_ms * 0.2,
                "generate": total_ms * 0.1,
                "total": total_ms,
            },
            cost={
                "embedding": 0.0,
                "input": round_money(cost_usd * 0.6),
                "output": round_money(cost_usd * 0.4),
                "rerank": 0.0,
                "total": cost_usd,
            },
            tokens=tokens,
        )
        for index, query_type in enumerate(
            ("lookup", "synthesis", "exact_term", "unanswerable"), start=1
        )
    ]
    return _eval_run(entries, label=label, rerank_enabled=rerank_enabled, overall=quality)


def _write_run(directory: Path, filename: str, run: Mapping[str, Any]) -> Path:
    path = directory / filename
    write_json(path, run)
    return path


def test_percentile_nearest_rank_definition() -> None:
    samples = [10, 20, 30, 40, 50]
    assert percentile(samples, 50) == 30
    assert percentile(samples, 95) == 50

    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([1, 2, 3, 4], 95) == 4
    assert percentile([7], 50) == 7
    assert percentile([7], 95) == 7
    assert percentile([0, 100], 50) == 0
    assert percentile([0, 100], 95) == 100
    assert percentile([50, 10, 40, 20, 30], 50) == 30


def test_percentile_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 0)
    with pytest.raises(ValueError):
        percentile([1.0], 101)
    with pytest.raises(ValueError):
        percentile([1.0, math.nan], 50)


def test_timer_summary_uses_hand_computed_percentiles() -> None:
    timer = StageTimer()
    for value in (10.0, 20.0, 30.0, 40.0, 50.0):
        timer.record("embed", value)

    stats = timer.summary()["embed"]
    assert stats.count == 5
    assert stats.mean_ms == 30.0
    assert stats.p50_ms == 30.0
    assert stats.p95_ms == 50.0
    assert stats.total_ms == 150.0

    payload = timer.to_dict()
    assert payload["event_count"] == 5
    assert payload["total_ms"] == 150.0
    assert payload["stages"]["embed"]["p95_ms"] == 50.0


def test_timer_instances_do_not_share_state() -> None:
    first = StageTimer()
    second = StageTimer()
    assert first.summary() == {}
    assert second.summary() == {}

    first.record("embed", 5.0)
    second.record("retrieve", 7.0)

    assert list(first.summary()) == ["embed"]
    assert list(second.summary()) == ["retrieve"]
    assert first.summary()["embed"].count == 1
    assert second.summary()["retrieve"].count == 1

    with timed("standalone") as stopwatch:
        time.sleep(0.001)
    assert stopwatch.elapsed_ms >= 0.0
    assert list(first.summary()) == ["embed"]
    assert list(second.summary()) == ["retrieve"]

    first.record("embed", 7.0)
    assert first.summary()["embed"].count == 2
    assert second.summary()["retrieve"].count == 1


def test_timer_records_stage_isolation_and_sorted_output() -> None:
    timer = StageTimer()
    timer.record("rerank", 4.0)
    timer.record("embed", 2.0)
    timer.record("custom_stage", 1.0)

    summary = timer.summary()
    assert list(summary) == ["custom_stage", "embed", "rerank"]
    assert list(timer.to_dict()["stages"]) == ["custom_stage", "embed", "rerank"]
    assert json.dumps(timer.to_dict(), sort_keys=True) == json.dumps(
        timer.to_dict(), sort_keys=True
    )


def test_timer_both_context_manager_forms_record() -> None:
    timer = StageTimer()
    with timer.timed("rerank"):
        time.sleep(0.002)
    with timed(timer, "generate"):
        time.sleep(0.001)

    with timed(timer, "  chunk_score  "):
        pass

    summary = timer.summary()
    assert set(summary) == {"chunk_score", "generate", "rerank"}
    assert 0.0 < summary["rerank"].mean_ms < 5000.0
    assert 0.0 < summary["generate"].mean_ms < 5000.0


def test_timer_records_even_when_block_raises() -> None:
    timer = StageTimer()
    with pytest.raises(RuntimeError, match="boom"), timer.timed("embed"):
        raise RuntimeError("boom")
    assert timer.summary()["embed"].count == 1


def test_timer_rejects_invalid_samples_and_labels() -> None:
    timer = StageTimer()
    timer.record("embed", 1.0)
    with pytest.raises(ValueError):
        timer.record("", 1.0)
    with pytest.raises(ValueError):
        timer.record("embed", -1.0)
    with pytest.raises(ValueError):
        timer.record("embed", math.nan)
    with pytest.raises(TypeError):
        timer.record(1, 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        timed("one_stage", "extra_stage")  # type: ignore[misc]
    with pytest.raises(TypeError):
        timed(timer)  # type: ignore[misc]
    with pytest.raises(TypeError):
        timed(1.0)  # type: ignore[call-overload]


def test_stopwatch_reports_only_after_exit() -> None:
    stopwatch = Stopwatch()
    with pytest.raises(RuntimeError):
        _ = stopwatch.elapsed_ms
    with pytest.raises(RuntimeError):
        stopwatch.__exit__(None, None, None)

    stopwatch.__enter__()
    with pytest.raises(RuntimeError):
        stopwatch.__enter__()
    time.sleep(0.001)
    stopwatch.__exit__(None, None, None)
    assert stopwatch.elapsed_ms > 0.0


def test_package_exports_the_public_api_including_lazy_main() -> None:
    import obs

    assert obs.main is tradeoff_main
    for name in ("StageTimer", "timed", "TokenUsage", "estimate_cost", "aggregate"):
        assert hasattr(obs, name)


@pytest.fixture(scope="module")
def pricing() -> Pricing:
    return load_pricing(PRICING_PATH)


def test_load_pricing_reads_repo_table(pricing: Pricing) -> None:
    assert pricing.source == PRICING_PATH_STR
    assert "gpt-4o-mini" in pricing.llm
    assert pricing.rerank["cohere-rerank-3.5"].per_1k_pairs == pytest.approx(0.002)
    assert pricing.embedding["text-embedding-3-small"].per_1k_tokens == pytest.approx(0.00002)


def test_estimate_cost_hand_computed_against_pricing_json(pricing: Pricing) -> None:
    usage = TokenUsage(
        input_tokens=1000,
        output_tokens=1000,
        embedding_tokens=1000,
        rerank_pairs=1000,
    )
    cost = estimate_cost(
        usage,
        model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
        rerank_model="cohere-rerank-3.5",
        pricing=pricing,
    )

    assert cost.input_usd == pytest.approx(0.00015, abs=1e-12)
    assert cost.output_usd == pytest.approx(0.0006, abs=1e-12)
    assert cost.embedding_usd == pytest.approx(0.00002, abs=1e-12)
    assert cost.rerank_usd == pytest.approx(0.002, abs=1e-12)
    assert cost.total_usd == pytest.approx(0.00015 + 0.0006 + 0.00002 + 0.002, abs=1e-12)
    assert cost.total_usd == pytest.approx(
        cost.embedding_usd + cost.input_usd + cost.output_usd + cost.rerank_usd,
        abs=1e-12,
    )

    payload = cost.to_dict()
    assert set(payload) == {
        "embedding_usd",
        "input_usd",
        "output_usd",
        "rerank_usd",
        "total_usd",
    }
    assert payload["total_usd"] == pytest.approx(0.00277, abs=1e-12)
    assert payload["total_usd"] == pytest.approx(
        payload["embedding_usd"]
        + payload["input_usd"]
        + payload["output_usd"]
        + payload["rerank_usd"],
        abs=1e-12,
    )


def test_estimate_cost_scales_per_thousand_tokens_not_per_token(pricing: Pricing) -> None:
    usage = TokenUsage(input_tokens=500, output_tokens=250)
    cost = estimate_cost(
        usage,
        model="gpt-4o",
        embedding_model="hashing-256",
        rerank_model="lexical-overlap-v1",
        pricing=pricing,
    )
    assert cost.input_usd == pytest.approx(0.00125, abs=1e-12)
    assert cost.output_usd == pytest.approx(0.0025, abs=1e-12)
    assert cost.embedding_usd == 0.0
    assert cost.total_usd == pytest.approx(0.00375, abs=1e-12)


def test_estimate_cost_exposes_rerank_bucket_and_total_is_sum(pricing: Pricing) -> None:
    usage = TokenUsage(embedding_tokens=2000, rerank_pairs=1500)
    cost = estimate_cost(
        usage,
        model="deterministic-v1",
        embedding_model="text-embedding-3-large",
        rerank_model="cohere-rerank-3.5",
        pricing=pricing,
    )
    assert cost.embedding_usd == pytest.approx(0.00026, abs=1e-12)
    assert cost.input_usd == 0.0
    assert cost.output_usd == 0.0
    assert cost.rerank_usd == pytest.approx(0.003, abs=1e-12)
    assert cost.total_usd == pytest.approx(0.00026 + 0.003, abs=1e-12)
    assert cost.total_usd == pytest.approx(
        cost.embedding_usd + cost.input_usd + cost.output_usd + cost.rerank_usd,
        abs=1e-12,
    )


def test_cost_breakdown_rejects_total_that_is_not_the_sum_of_buckets() -> None:
    with pytest.raises(ValueError, match="must equal"):
        CostBreakdown(
            embedding_usd=0.1,
            input_usd=0.0,
            output_usd=0.0,
            rerank_usd=0.0,
            total_usd=0.2,
        )


def test_zero_priced_models_report_zero_without_hiding_unknown_models(
    pricing: Pricing,
) -> None:
    usage = TokenUsage(input_tokens=1000, output_tokens=1000, embedding_tokens=1000)
    cost = estimate_cost(
        usage,
        model="deterministic-v1",
        embedding_model="hashing-256",
        rerank_model="lexical-overlap-v1",
        pricing=pricing,
    )
    assert cost.total_usd == 0.0
    assert cost.rerank_usd == 0.0
    assert cost.to_dict()["rerank_usd"] == 0.0


@pytest.mark.parametrize(
    ("model", "embedding_model", "rerank_model", "bad_model", "category"),
    [
        ("missing-llm", "hashing-256", "lexical-overlap-v1", "missing-llm", "llm"),
        (
            "gpt-4o-mini",
            "missing-embedding",
            "lexical-overlap-v1",
            "missing-embedding",
            "embedding",
        ),
        ("gpt-4o-mini", "hashing-256", "missing-rerank", "missing-rerank", "rerank"),
    ],
)
def test_unknown_model_raises_and_names_model_and_file(
    pricing: Pricing,
    model: str,
    embedding_model: str,
    rerank_model: str,
    bad_model: str,
    category: str,
) -> None:
    with pytest.raises(UnknownModelError) as excinfo:
        estimate_cost(
            TokenUsage(),
            model=model,
            embedding_model=embedding_model,
            rerank_model=rerank_model,
            pricing=pricing,
        )
    error = excinfo.value
    assert error.model == bad_model
    assert error.category == category
    message = str(error)
    assert bad_model in message
    assert PRICING_PATH_STR in message
    assert "0.0" in message


def test_token_usage_validates_counts() -> None:
    with pytest.raises(ValueError):
        TokenUsage(input_tokens=-1)
    with pytest.raises(TypeError):
        TokenUsage(output_tokens=1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TokenUsage(rerank_pairs=True)  # type: ignore[arg-type]


def test_pricing_file_validation(tmp_path: Path) -> None:
    good_llm = {"model-a": {"input_per_1k": 0.1, "output_per_1k": 0.2}}
    good_embedding = {"embed-a": {"per_1k_tokens": 0.0}}
    good_rerank = {"rerank-a": {"per_1k_pairs": 0.0}}

    missing_rerank = {"llm": good_llm, "embedding": good_embedding}
    path = tmp_path / "missing_section.json"
    write_json(path, missing_rerank)
    with pytest.raises(ValueError, match="rerank"):
        load_pricing(path)

    negative = {
        "llm": {"model-a": {"input_per_1k": -0.1, "output_per_1k": 0.2}},
        "embedding": good_embedding,
        "rerank": good_rerank,
    }
    path = tmp_path / "negative.json"
    write_json(path, negative)
    with pytest.raises(ValueError, match="input_per_1k"):
        load_pricing(path)

    empty = {"llm": {}, "embedding": good_embedding, "rerank": good_rerank}
    path = tmp_path / "empty.json"
    write_json(path, empty)
    with pytest.raises(ValueError, match="empty"):
        load_pricing(path)

    path = tmp_path / "not_an_object.json"
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="top level"):
        load_pricing(path)


def test_aggregate_excludes_null_entries_and_reports_counts() -> None:
    run = _null_tolerant_run()
    summary = aggregate(run)

    assert summary.n_queries == 5
    assert summary.n_with_latency == 3
    assert summary.n_with_cost == 3
    assert summary.n_with_tokens == 2

    assert summary.total_ms == pytest.approx(17.0)
    assert summary.mean_ms == pytest.approx(17.0 / 3.0)
    assert summary.mean_ms != pytest.approx(17.0 / 5.0)
    assert summary.p50_ms == 6.0
    assert summary.p95_ms == 8.0

    assert summary.total_usd == pytest.approx(0.008)
    assert summary.mean_usd_per_query == pytest.approx(0.008 / 3.0)
    assert summary.mean_input_tokens == pytest.approx(150.0)
    assert summary.mean_output_tokens == pytest.approx(30.0)

    assert summary.bottleneck_stage == "embed"
    assert summary.stage_mean_ms["embed"] == pytest.approx((2.0 + 4.0 + 1.0) / 3.0)
    assert summary.stage_mean_ms["retrieve"] == pytest.approx((1.0 + 2.0 + 1.0) / 3.0)
    assert summary.stage_mean_ms["rerank"] == pytest.approx((2.0 + 0.0) / 2.0)
    assert summary.stage_mean_ms["generate"] == pytest.approx((1.0 + 2.0 + 1.0) / 3.0)
    assert summary.stage_share["embed"] == pytest.approx((2 / 6 + 4 / 8 + 1 / 3) / 3.0)

    payload = summary.to_dict()
    assert list(payload["stage_mean_ms"]) == sorted(payload["stage_mean_ms"])
    assert payload["by_query_type"]["exact_term"]["n_with_latency"] == 0
    assert payload["by_query_type"]["exact_term"]["latency_ms"]["p50"] is None
    assert payload["by_query_type"]["exact_term"]["cost_usd"]["mean_per_query"] is None
    assert payload["latency_ms"]["p50"] == 6.0


def test_aggregate_by_query_type_breakdown() -> None:
    summary = aggregate(_null_tolerant_run())
    by_type = summary.by_query_type

    assert list(by_type) == ["exact_term", "lookup", "synthesis", "unanswerable"]
    assert by_type["lookup"].n_queries == 1
    assert by_type["lookup"].p50_ms == 6.0
    assert by_type["synthesis"].n_queries == 2
    assert by_type["synthesis"].n_with_latency == 1
    assert by_type["synthesis"].p50_ms == 8.0
    assert by_type["synthesis"].p95_ms == 8.0
    assert by_type["exact_term"].n_queries == 1
    assert by_type["exact_term"].n_with_latency == 0
    assert by_type["exact_term"].mean_ms is None
    assert by_type["unanswerable"].p50_ms == 3.0
    assert by_type["unanswerable"].n_with_latency == 1


def test_aggregate_includes_present_rerank_bucket_in_total_cost() -> None:
    """A stale total that omits the rerank bucket must not hide rerank spend."""
    entry = _entry(
        "q001",
        "lookup",
        latency={"embed": 1.0, "total": 1.0},
        cost={
            "embedding": 0.0001,
            "input": 0.001,
            "output": 0.002,
            "rerank": 0.004,
            "total": 0.0031,
        },
        tokens={
            "input_tokens": 10,
            "output_tokens": 5,
            "embedding_tokens": 2,
            "rerank_pairs": 4,
        },
    )
    summary = aggregate(_eval_run([entry]))
    assert summary.n_with_cost == 1
    assert summary.total_usd == pytest.approx(0.0001 + 0.001 + 0.002 + 0.004)
    assert summary.mean_usd_per_query == pytest.approx(0.0071)


def test_aggregate_tolerates_legacy_cost_without_rerank_bucket() -> None:
    entry = _entry(
        "q001",
        "lookup",
        latency={"embed": 1.0, "total": 1.0},
        cost={"embedding": 0.0001, "input": 0.001, "output": 0.002, "total": 0.0031},
    )
    summary = aggregate(_eval_run([entry]))
    assert summary.n_with_cost == 1
    assert summary.total_usd == pytest.approx(0.0031)


def test_aggregate_treats_null_rerank_bucket_as_zero() -> None:
    entry = _entry(
        "q001",
        "lookup",
        latency=None,
        cost={
            "embedding": 0.0,
            "input": 0.001,
            "output": 0.002,
            "rerank": None,
            "total": 0.003,
        },
    )
    summary = aggregate(_eval_run([entry]))
    assert summary.total_usd == pytest.approx(0.003)


def test_aggregate_derives_cost_total_when_total_missing_but_rerank_present() -> None:
    entry = _entry(
        "q001",
        "lookup",
        latency=None,
        cost={"input": 0.001, "rerank": 0.002},
    )
    summary = aggregate(_eval_run([entry]))
    assert summary.total_usd == pytest.approx(0.003)


def test_aggregate_all_null_latency_is_none_not_zero() -> None:
    run = _eval_run(
        [
            _entry("q001", "lookup", latency=None, cost=None),
            _entry("q002", "lookup", latency=None, cost=None),
        ]
    )
    summary = aggregate(run)
    assert summary.n_queries == 2
    assert summary.n_with_latency == 0
    assert summary.n_with_cost == 0
    assert summary.p50_ms is None
    assert summary.p95_ms is None
    assert summary.mean_ms is None
    assert summary.total_ms is None
    assert summary.mean_usd_per_query is None
    assert summary.total_usd is None
    assert summary.bottleneck_stage is None
    assert summary.stage_mean_ms == {}


def test_bottleneck_is_stage_with_largest_mean_share() -> None:
    entry = _entry(
        "q001",
        "lookup",
        latency={
            "embed": 1.0,
            "retrieve": 1.0,
            "rerank": 6.0,
            "generate": 1.0,
            "total": 9.0,
        },
        cost={"embedding": 0.0, "input": 0.0, "output": 0.0, "total": 0.0},
    )
    summary = aggregate(_eval_run([entry]))
    assert summary.bottleneck_stage == "rerank"
    assert summary.stage_share["rerank"] == pytest.approx(6.0 / 9.0)


def test_bottleneck_tie_breaks_alphabetically() -> None:
    entry = _entry(
        "q001",
        "lookup",
        latency={
            "embed": 1.0,
            "retrieve": 1.0,
            "rerank": 1.0,
            "generate": 1.0,
            "total": 4.0,
        },
        cost=None,
    )
    summary = aggregate(_eval_run([entry]))
    assert summary.bottleneck_stage == "embed"


def test_bottleneck_falls_back_to_absolute_mean_when_totals_are_zero() -> None:
    entry = _entry(
        "q001",
        "lookup",
        latency={"embed": 0.3, "retrieve": 0.1, "total": 0.0},
        cost=None,
    )
    summary = aggregate(_eval_run([entry]))
    assert summary.stage_share == {"embed": 0.0, "retrieve": 0.0}
    assert summary.bottleneck_stage == "embed"


def test_aggregate_is_deterministic_and_does_not_mutate_input() -> None:
    run = _null_tolerant_run()
    snapshot = json.loads(json.dumps(run))
    first = aggregate(run).to_dict()
    second = aggregate(run).to_dict()
    assert run == snapshot
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_aggregate_rejects_malformed_entries() -> None:
    with pytest.raises(ValueError, match="per_query"):
        aggregate({"overall": {}})
    with pytest.raises(ValueError, match="list"):
        aggregate({"per_query": "nope"})
    with pytest.raises(ValueError, match="query_type"):
        aggregate({"per_query": [{"qid": "q001", "latency_ms": None, "cost_usd": None}]})
    with pytest.raises(ValueError, match=r"per_query\[q001\]\.latency_ms"):
        aggregate(_eval_run([_entry("q001", "lookup", latency={"embed": "slow"}, cost=None)]))
    with pytest.raises(ValueError, match="must be >= 0"):
        aggregate(
            _eval_run(
                [
                    _entry(
                        "q001",
                        "lookup",
                        latency={"embed": 1.0, "total": -1.0},
                        cost=None,
                    )
                ]
            )
        )
    with pytest.raises(ValueError, match=r"per_query\[q001\]\.cost_usd\.total"):
        aggregate(
            _eval_run(
                [
                    _entry(
                        "q001",
                        "lookup",
                        latency=None,
                        cost={
                            "embedding": 0.0,
                            "input": 0.0,
                            "output": 0.0,
                            "total": "free",
                        },
                    )
                ]
            )
        )


_QUALITY_BASE: Final[dict[str, float]] = {
    "faithfulness": 0.8,
    "answer_relevancy": 0.7,
    "context_precision": 0.6,
    "context_recall": 0.5,
}
_QUALITY_RERANK_OFF: Final[dict[str, float]] = {
    "faithfulness": 0.8,
    "answer_relevancy": 0.7,
    "context_precision": 0.4,
    "context_recall": 0.5,
}
_TOKENS: Final[dict[str, int]] = {
    "input_tokens": 1000,
    "output_tokens": 100,
    "embedding_tokens": 200,
    "rerank_pairs": 10,
}


def test_tradeoff_matches_schema_keys_and_is_byte_deterministic(tmp_path: Path) -> None:
    baseline = _run_with_constant_totals(
        label="baseline",
        quality=_QUALITY_BASE,
        total_ms=8.0,
        cost_usd=0.002,
        tokens=_TOKENS,
    )
    rerank_off = _run_with_constant_totals(
        label="rerank_off",
        quality=_QUALITY_RERANK_OFF,
        total_ms=4.0,
        cost_usd=0.001,
        tokens=_TOKENS,
        rerank_enabled=False,
    )
    baseline_path = _write_run(tmp_path, "baseline_metrics.json", baseline)
    rerank_off_path = _write_run(tmp_path, "rerank_off_metrics.json", rerank_off)

    out_one = tmp_path / "one" / "cost_quality.json"
    out_two = tmp_path / "two" / "cost_quality.json"
    argv = ["--runs", str(baseline_path), str(rerank_off_path)]
    assert tradeoff_main([*argv, "--out", str(out_one)]) == 0
    assert tradeoff_main([*argv, "--out", str(out_two)]) == 0
    assert out_one.read_bytes() == out_two.read_bytes()

    payload = read_json(out_one)
    assert set(payload) == {"schema_version", "variants", "tradeoffs"}
    assert payload["schema_version"] == "1.0"

    variants = payload["variants"]
    assert [variant["variant"] for variant in variants] == ["baseline", "rerank_off"]
    for variant in variants:
        assert set(variant) == {
            "variant",
            "config",
            "quality",
            "cost",
            "latency",
            "n_questions",
        }
        assert set(variant["quality"]) == set(METRIC_NAMES)
        assert set(variant["cost"]) == {
            "mean_usd_per_query",
            "total_usd",
            "mean_input_tokens",
            "mean_output_tokens",
        }
        assert set(variant["latency"]) == {
            "p50_ms",
            "p95_ms",
            "mean_ms",
            "bottleneck_stage",
        }
        assert variant["n_questions"] == 4
        assert variant["latency"]["bottleneck_stage"] == "embed"

    baseline_variant, off_variant = variants
    assert baseline_variant["config"]["rerank_enabled"] is True
    assert off_variant["config"]["rerank_enabled"] is False
    assert baseline_variant["latency"]["p50_ms"] == pytest.approx(8.0)
    assert off_variant["latency"]["p50_ms"] == pytest.approx(4.0)
    assert baseline_variant["cost"]["mean_usd_per_query"] == pytest.approx(0.002)
    assert baseline_variant["cost"]["total_usd"] == pytest.approx(0.008)
    assert baseline_variant["cost"]["mean_input_tokens"] == pytest.approx(1000.0)
    assert baseline_variant["cost"]["mean_output_tokens"] == pytest.approx(100.0)

    assert len(payload["tradeoffs"]) == 1
    tradeoff = payload["tradeoffs"][0]
    assert set(tradeoff) == {
        "from",
        "to",
        "quality_delta",
        "cost_delta_usd",
        "latency_delta_ms",
        "verdict",
    }
    assert (tradeoff["from"], tradeoff["to"]) == ("baseline", "rerank_off")
    assert tradeoff["quality_delta"]["context_precision"] == pytest.approx(-0.2)
    assert set(tradeoff["quality_delta"]) <= set(METRIC_NAMES)
    assert tradeoff["cost_delta_usd"] == pytest.approx(-0.001)
    assert tradeoff["latency_delta_ms"] == pytest.approx(-4.0)
    assert tradeoff["verdict"] == "not_worth_it"


def test_tradeoff_verdicts_and_null_quality_delta(tmp_path: Path) -> None:
    low = _run_with_constant_totals(
        label="a_low",
        quality={
            "faithfulness": 0.5,
            "answer_relevancy": 0.5,
            "context_precision": 0.5,
            "context_recall": 0.5,
        },
        total_ms=10.0,
        cost_usd=0.01,
    )
    high = _run_with_constant_totals(
        label="b_high",
        quality={
            "faithfulness": 0.8,
            "answer_relevancy": 0.8,
            "context_precision": 0.8,
            "context_recall": 0.8,
        },
        total_ms=20.0,
        cost_usd=0.02,
    )
    costly = _run_with_constant_totals(
        label="c_same_costly",
        quality={
            "faithfulness": 0.8,
            "answer_relevancy": 0.8,
            "context_precision": 0.8,
            "context_recall": None,
        },
        total_ms=30.0,
        cost_usd=0.03,
    )
    paths = [
        _write_run(tmp_path, "a.json", low),
        _write_run(tmp_path, "b.json", high),
        _write_run(tmp_path, "c.json", costly),
    ]
    out = tmp_path / "cost_quality.json"
    assert tradeoff_main(["--runs", *(str(path) for path in paths), "--out", str(out)]) == 0

    payload = read_json(out)
    assert [variant["variant"] for variant in payload["variants"]] == [
        "a_low",
        "b_high",
        "c_same_costly",
    ]
    assert [(item["from"], item["to"]) for item in payload["tradeoffs"]] == [
        ("a_low", "b_high"),
        ("b_high", "c_same_costly"),
    ]
    first, second = payload["tradeoffs"]
    assert first["verdict"] == "worth_it"
    assert second["verdict"] == "not_worth_it"
    assert first["cost_delta_usd"] == pytest.approx(0.01)
    assert second["latency_delta_ms"] == pytest.approx(10.0)

    assert "context_recall" not in second["quality_delta"]
    assert second["quality_delta"]["faithfulness"] == pytest.approx(0.0)


def test_tradeoff_verdict_insufficient_data_when_quality_is_null(tmp_path: Path) -> None:
    unknown = _run_with_constant_totals(
        label="a_unknown",
        quality=dict.fromkeys(METRIC_NAMES),
        total_ms=10.0,
        cost_usd=0.01,
    )
    known = _run_with_constant_totals(
        label="b_known",
        quality=_QUALITY_BASE,
        total_ms=10.0,
        cost_usd=0.01,
    )
    paths = [
        _write_run(tmp_path, "a.json", unknown),
        _write_run(tmp_path, "b.json", known),
    ]
    out = tmp_path / "cost_quality.json"
    assert tradeoff_main(["--runs", *(str(path) for path in paths), "--out", str(out)]) == 0
    tradeoff = read_json(out)["tradeoffs"][0]
    assert tradeoff["quality_delta"] == {}
    assert tradeoff["verdict"] == "insufficient_data"


def test_tradeoff_variant_names_are_unique_and_fall_back_to_file_stem(
    tmp_path: Path,
) -> None:
    duplicate_one = _run_with_constant_totals(
        label="same", quality=_QUALITY_BASE, total_ms=10.0, cost_usd=0.01
    )
    duplicate_two = _run_with_constant_totals(
        label="same", quality=_QUALITY_BASE, total_ms=10.0, cost_usd=0.01
    )
    unlabeled = _run_with_constant_totals(
        label="", quality=_QUALITY_BASE, total_ms=10.0, cost_usd=0.01
    )
    paths = [
        _write_run(tmp_path, "first.json", duplicate_one),
        _write_run(tmp_path, "second.json", duplicate_two),
        _write_run(tmp_path, "third_metrics.json", unlabeled),
    ]
    out = tmp_path / "cost_quality.json"
    assert tradeoff_main(["--runs", *(str(path) for path in paths), "--out", str(out)]) == 0
    names = [variant["variant"] for variant in read_json(out)["variants"]]
    assert names == ["same", "same__2", "third_metrics"]


def test_tradeoff_default_output_honours_reports_dir_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports_dir = tmp_path / "reports"
    monkeypatch.setenv("RAG_REPORTS_DIR", str(reports_dir))
    run = _run_with_constant_totals(
        label="only", quality=_QUALITY_BASE, total_ms=10.0, cost_usd=0.01
    )
    path = _write_run(tmp_path, "only_metrics.json", run)

    assert tradeoff_main(["--runs", str(path)]) == 0
    assert (reports_dir / "cost_quality.json").is_file()


def test_tradeoff_reports_missing_input_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "cost_quality.json"
    missing = tmp_path / "missing_metrics.json"
    assert tradeoff_main(["--runs", str(missing), "--out", str(out)]) == 2
    captured = capsys.readouterr()
    assert "missing_metrics.json" in captured.err
    assert not out.exists()
