"""Aggregate a schema §6 evaluation run into latency/cost summaries."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from common.io import stable_float
from obs.cost import round_money
from obs.timer import percentile

__all__ = ["LatencyCostSummary", "aggregate"]

_TOTAL_KEY: Final[str] = "total"
_COST_BUCKETS: Final[tuple[str, ...]] = ("embedding", "input", "output", "rerank")
_COST_BASE_BUCKETS: Final[tuple[str, ...]] = ("embedding", "input", "output")
_TOKEN_FIELDS: Final[tuple[str, ...]] = (
    "input_tokens",
    "output_tokens",
    "embedding_tokens",
    "rerank_pairs",
)


def _require_number_or_null(value: object, *, path: str) -> float | None:
    """Return ``value`` as a finite float, ``None`` for JSON ``null``, else raise."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a number or null, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{path} must be finite, got {value!r}")
    return number


def _ensure_non_negative(value: float, *, path: str) -> float:
    if value < 0.0:
        raise ValueError(f"{path} must be >= 0, got {value!r}")
    return value


def _extract_total(record: Mapping[str, Any], *, path: str) -> float | None:
    """Latency total: prefer explicit ``total``, else sum the available stages."""
    total = _require_number_or_null(record.get(_TOTAL_KEY), path=f"{path}.total")
    if total is not None:
        return _ensure_non_negative(total, path=f"{path}.total")
    components: list[float] = []
    for key, value in record.items():
        if key == _TOTAL_KEY:
            continue
        component = _require_number_or_null(value, path=f"{path}.{key}")
        if component is None:
            continue
        components.append(_ensure_non_negative(component, path=f"{path}.{key}"))
    return sum(components) if components else None


def _cost_total(record: Mapping[str, Any], *, path: str) -> float | None:
    """Auditable USD total for one query."""
    values: dict[str, float] = {}
    for bucket in _COST_BUCKETS:
        if bucket not in record:
            continue
        number = _require_number_or_null(record[bucket], path=f"{path}.{bucket}")
        if number is None:
            continue
        values[bucket] = _ensure_non_negative(number, path=f"{path}.{bucket}")

    explicit = _require_number_or_null(record.get(_TOTAL_KEY), path=f"{path}.total")
    if explicit is not None:
        explicit = _ensure_non_negative(explicit, path=f"{path}.total")

    if all(bucket in values for bucket in _COST_BASE_BUCKETS):
        return sum(values.get(bucket, 0.0) for bucket in _COST_BUCKETS)
    if explicit is not None:
        return explicit
    return sum(values.values()) if values else None


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


@dataclass(frozen=True, slots=True)
class LatencyCostSummary:
    """Latency and cost statistics for a set of queries."""

    n_queries: int
    n_with_latency: int
    n_with_cost: int
    n_with_tokens: int
    p50_ms: float | None
    p95_ms: float | None
    mean_ms: float | None
    total_ms: float | None
    mean_usd_per_query: float | None
    total_usd: float | None
    mean_input_tokens: float | None
    mean_output_tokens: float | None
    mean_embedding_tokens: float | None
    mean_rerank_pairs: float | None
    bottleneck_stage: str | None
    stage_mean_ms: Mapping[str, float]
    stage_share: Mapping[str, float]
    by_query_type: Mapping[str, LatencyCostSummary]

    def to_dict(self) -> dict[str, Any]:
        """Stable JSON-ready form; unknown values stay ``null`` rather than becoming 0."""

        def _float_or_null(value: float | None) -> float | None:
            return None if value is None else stable_float(value)

        def _money_or_null(value: float | None) -> float | None:
            return None if value is None else round_money(value)

        return {
            "n_queries": self.n_queries,
            "n_with_latency": self.n_with_latency,
            "n_with_cost": self.n_with_cost,
            "n_with_tokens": self.n_with_tokens,
            "latency_ms": {
                "p50": _float_or_null(self.p50_ms),
                "p95": _float_or_null(self.p95_ms),
                "mean": _float_or_null(self.mean_ms),
                "total": _float_or_null(self.total_ms),
            },
            "cost_usd": {
                "mean_per_query": _money_or_null(self.mean_usd_per_query),
                "total": _money_or_null(self.total_usd),
            },
            "tokens": {
                "mean_input": _float_or_null(self.mean_input_tokens),
                "mean_output": _float_or_null(self.mean_output_tokens),
                "mean_embedding": _float_or_null(self.mean_embedding_tokens),
                "mean_rerank_pairs": _float_or_null(self.mean_rerank_pairs),
            },
            "bottleneck_stage": self.bottleneck_stage,
            "stage_mean_ms": {
                stage: stable_float(value) for stage, value in sorted(self.stage_mean_ms.items())
            },
            "stage_share": {
                stage: stable_float(value) for stage, value in sorted(self.stage_share.items())
            },
            "by_query_type": {
                query_type: summary.to_dict()
                for query_type, summary in sorted(self.by_query_type.items())
            },
        }


class _Region:
    """Mutable accumulator for one grouping (whole run or one ``query_type``)."""

    __slots__ = (
        "costs",
        "latencies",
        "n_queries",
        "n_with_tokens",
        "stage_shares",
        "stage_values",
        "token_values",
    )

    def __init__(self) -> None:
        self.n_queries = 0
        self.n_with_tokens = 0
        self.latencies: list[float] = []
        self.costs: list[float] = []
        self.stage_values: dict[str, list[float]] = {}
        self.stage_shares: dict[str, list[float]] = {}
        self.token_values: dict[str, list[float]] = {field: [] for field in _TOKEN_FIELDS}

    def add(self, entry: Mapping[str, Any], qid: str) -> None:
        self.n_queries += 1
        self._add_latency(entry.get("latency_ms"), qid)
        self._add_cost(entry.get("cost_usd"), qid)
        self._add_tokens(entry, qid)

    def _add_latency(self, latency: object, qid: str) -> None:
        if latency is None:
            return
        path = f"per_query[{qid}].latency_ms"
        if not isinstance(latency, Mapping):
            raise ValueError(f"{path} must be an object or null, got {latency!r}")
        record = latency
        total = _extract_total(record, path=path)
        stage_totals: dict[str, float] = {}
        for key, value in record.items():
            if key == _TOTAL_KEY:
                continue
            number = _require_number_or_null(value, path=f"{path}.{key}")
            if number is None:
                continue
            stage_totals[key] = _ensure_non_negative(number, path=f"{path}.{key}")
            self.stage_values.setdefault(key, []).append(number)
        if total is None:
            return
        self.latencies.append(total)
        if total <= 0.0:
            return
        for stage, value in stage_totals.items():
            self.stage_shares.setdefault(stage, []).append(value / total)

    def _add_cost(self, cost: object, qid: str) -> None:
        if cost is None:
            return
        path = f"per_query[{qid}].cost_usd"
        if not isinstance(cost, Mapping):
            raise ValueError(f"{path} must be an object or null, got {cost!r}")
        total = _cost_total(cost, path=path)
        if total is not None:
            self.costs.append(total)

    def _add_tokens(self, entry: Mapping[str, Any], qid: str) -> None:
        raw = entry.get("token_usage")
        if raw is None:
            raw = entry.get("tokens")
        if raw is None:
            return
        path = f"per_query[{qid}].token_usage"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{path} must be an object or null, got {raw!r}")
        seen_any = False
        for field in _TOKEN_FIELDS:
            if field not in raw:
                continue
            number = _require_number_or_null(raw[field], path=f"{path}.{field}")
            if number is None:
                continue
            number = _ensure_non_negative(number, path=f"{path}.{field}")
            self.token_values[field].append(number)
            seen_any = True
        if seen_any:
            self.n_with_tokens += 1

    def build(self, by_query_type: Mapping[str, LatencyCostSummary]) -> LatencyCostSummary:
        latencies = self.latencies
        costs = self.costs
        stage_names = sorted(self.stage_values)

        stage_mean_ms: dict[str, float] = {}
        stage_share: dict[str, float] = {}
        for stage in stage_names:
            mean_value = _mean(self.stage_values[stage])
            stage_mean_ms[stage] = 0.0 if mean_value is None else mean_value
            share_value = _mean(self.stage_shares.get(stage, []))
            stage_share[stage] = 0.0 if share_value is None else share_value

        bottleneck_stage: str | None = None
        if stage_names:
            if any(total > 0.0 for total in latencies):
                bottleneck_stage = max(stage_names, key=lambda name: stage_share[name])
            else:
                bottleneck_stage = max(stage_names, key=lambda name: stage_mean_ms[name])

        mean_cost = _mean(costs)
        return LatencyCostSummary(
            n_queries=self.n_queries,
            n_with_latency=len(latencies),
            n_with_cost=len(costs),
            n_with_tokens=self.n_with_tokens,
            p50_ms=percentile(latencies, 50.0) if latencies else None,
            p95_ms=percentile(latencies, 95.0) if latencies else None,
            mean_ms=_mean(latencies),
            total_ms=sum(latencies) if latencies else None,
            mean_usd_per_query=mean_cost,
            total_usd=sum(costs) if costs else None,
            mean_input_tokens=_mean(self.token_values["input_tokens"]),
            mean_output_tokens=_mean(self.token_values["output_tokens"]),
            mean_embedding_tokens=_mean(self.token_values["embedding_tokens"]),
            mean_rerank_pairs=_mean(self.token_values["rerank_pairs"]),
            bottleneck_stage=bottleneck_stage,
            stage_mean_ms=stage_mean_ms,
            stage_share=stage_share,
            by_query_type=by_query_type,
        )


def aggregate(eval_run: Mapping[str, Any]) -> LatencyCostSummary:
    """Summarise latency and cost from a schema §6 evaluation run."""
    per_query = eval_run.get("per_query")
    if per_query is None:
        raise ValueError("eval run is missing the 'per_query' list")
    if not isinstance(per_query, list):
        raise ValueError(f"eval run 'per_query' must be a list, got {type(per_query).__name__}")

    overall = _Region()
    by_type: dict[str, _Region] = {}
    for index, entry in enumerate(per_query):
        qid = f"#{index}"
        if not isinstance(entry, Mapping):
            raise ValueError(f"per_query[{index}] must be an object, got {entry!r}")
        raw_qid = entry.get("qid")
        if isinstance(raw_qid, str) and raw_qid:
            qid = raw_qid
        query_type = entry.get("query_type")
        if not isinstance(query_type, str) or not query_type:
            raise ValueError(f"per_query[{qid}].query_type must be a non-empty string")
        overall.add(entry, qid)
        by_type.setdefault(query_type, _Region()).add(entry, qid)

    type_summaries = {
        query_type: region.build({}) for query_type, region in sorted(by_type.items())
    }
    return overall.build(type_summaries)
