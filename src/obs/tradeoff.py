"""Build ``reports/cost_quality.json`` from evaluation runs."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from common.config import Settings
from common.io import read_json, stable_float, write_json
from common.types import METRIC_NAMES
from obs.aggregate import LatencyCostSummary, aggregate
from obs.cost import round_money

__all__ = ["QUALITY_EPSILON", "SCHEMA_VERSION", "build_cost_quality", "main"]

SCHEMA_VERSION: Final[str] = "1.0"
QUALITY_EPSILON: Final[float] = 0.01


def _read_eval_run(path: Path) -> Mapping[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path}: expected a JSON object at the top level")
    return cast(Mapping[str, Any], payload)


def _config(run: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = run.get("config")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("eval run 'config' must be an object")
    return cast(Mapping[str, Any], raw)


def _metric_or_none(value: object, *, path: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a number or null, got {value!r}")
    return float(value)


def _quality(run: Mapping[str, Any]) -> Mapping[str, float | None]:
    overall = run.get("overall")
    if overall is None:
        overall = {}
    if not isinstance(overall, Mapping):
        raise ValueError("eval run 'overall' must be an object")
    return {
        metric: _metric_or_none(overall.get(metric), path=f"overall.{metric}")
        for metric in METRIC_NAMES
    }


def _n_questions(run: Mapping[str, Any]) -> int:
    overall = run.get("overall")
    if isinstance(overall, Mapping):
        raw = overall.get("n_questions")
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
            return raw
    per_query = run.get("per_query")
    if isinstance(per_query, list):
        return len(per_query)
    return 0


def _quality_score(quality: Mapping[str, float | None]) -> float | None:
    values = [value for value in quality.values() if value is not None]
    return sum(values) / len(values) if values else None


def _quality_delta(before: _Variant, after: _Variant) -> float | None:
    before_score = _quality_score(before.quality)
    after_score = _quality_score(after.quality)
    if before_score is None or after_score is None:
        return None
    return after_score - before_score


def _verdict(
    quality_delta: float | None,
    cost_delta_usd: float | None,
    latency_delta_ms: float | None,
) -> str:
    if quality_delta is None:
        return "insufficient_data"
    if quality_delta > QUALITY_EPSILON:
        return "worth_it"
    if quality_delta < -QUALITY_EPSILON:
        return "not_worth_it"
    cost_increased = cost_delta_usd is not None and cost_delta_usd > 0.0
    latency_increased = latency_delta_ms is not None and latency_delta_ms > 0.0
    return "not_worth_it" if cost_increased or latency_increased else "neutral"


@dataclass(frozen=True, slots=True)
class _Variant:
    name: str
    config: Mapping[str, Any]
    quality: Mapping[str, float | None]
    summary: LatencyCostSummary
    n_questions: int

    @classmethod
    def from_run(cls, name: str, run: Mapping[str, Any]) -> _Variant:
        return cls(
            name=name,
            config=_config(run),
            quality=_quality(run),
            summary=aggregate(run),
            n_questions=_n_questions(run),
        )

    def to_dict(self) -> dict[str, Any]:
        summary = self.summary

        def _float_or_null(value: float | None) -> float | None:
            return None if value is None else stable_float(value)

        def _money_or_null(value: float | None) -> float | None:
            return None if value is None else round_money(value)

        return {
            "variant": self.name,
            "config": dict(self.config),
            "quality": {metric: _float_or_null(value) for metric, value in self.quality.items()},
            "cost": {
                "mean_usd_per_query": _money_or_null(summary.mean_usd_per_query),
                "total_usd": _money_or_null(summary.total_usd),
                "mean_input_tokens": _float_or_null(summary.mean_input_tokens),
                "mean_output_tokens": _float_or_null(summary.mean_output_tokens),
            },
            "latency": {
                "p50_ms": _float_or_null(summary.p50_ms),
                "p95_ms": _float_or_null(summary.p95_ms),
                "mean_ms": _float_or_null(summary.mean_ms),
                "bottleneck_stage": summary.bottleneck_stage,
            },
            "n_questions": self.n_questions,
        }


def _compare(before: _Variant, after: _Variant) -> dict[str, Any]:
    quality_delta: dict[str, float] = {}
    for metric in METRIC_NAMES:
        old = before.quality[metric]
        new = after.quality[metric]
        if old is not None and new is not None:
            quality_delta[metric] = stable_float(new - old)

    before_cost = before.summary.mean_usd_per_query
    after_cost = after.summary.mean_usd_per_query
    cost_delta = (
        None if before_cost is None or after_cost is None else round_money(after_cost - before_cost)
    )
    before_latency = before.summary.mean_ms
    after_latency = after.summary.mean_ms
    latency_delta = (
        None
        if before_latency is None or after_latency is None
        else stable_float(after_latency - before_latency)
    )
    score_delta = _quality_delta(before, after)
    return {
        "from": before.name,
        "to": after.name,
        "quality_delta": quality_delta,
        "cost_delta_usd": cost_delta,
        "latency_delta_ms": latency_delta,
        "verdict": _verdict(score_delta, cost_delta, latency_delta),
    }


def build_cost_quality(runs: Sequence[tuple[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """Build the schema §7 payload from ``(variant_name, eval_run)`` pairs."""
    if not runs:
        raise ValueError("at least one evaluation run is required")
    names: set[str] = set()
    ordered: list[_Variant] = []
    for name, run in runs:
        if not name:
            raise ValueError("variant name must be non-empty")
        if name in names:
            raise ValueError(f"duplicate variant name {name!r}")
        names.add(name)
        ordered.append(_Variant.from_run(name, run))

    tradeoffs = [_compare(ordered[index - 1], ordered[index]) for index in range(1, len(ordered))]
    tradeoffs.sort(key=lambda item: (str(item["from"]), str(item["to"])))

    return {
        "schema_version": SCHEMA_VERSION,
        "variants": [variant.to_dict() for variant in sorted(ordered, key=lambda v: v.name)],
        "tradeoffs": tradeoffs,
    }


def _unique_variant_name(run: Mapping[str, Any], stem: str, seen: set[str]) -> str:
    """Prefer the run's ``label``; fall back to the file stem; disambiguate deterministically."""
    label = run.get("label")
    base = label.strip() if isinstance(label, str) and label.strip() else stem
    candidate = base
    counter = 2
    while candidate in seen:
        candidate = f"{base}__{counter}"
        counter += 1
    seen.add(candidate)
    return candidate


def _default_output_path() -> Path:
    return Settings.load().reports_dir / "cost_quality.json"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns 0 on success, 2 on a readable error."""
    parser = argparse.ArgumentParser(
        prog="python -m obs.tradeoff",
        description="Write reports/cost_quality.json from evaluation runs.",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        type=Path,
        metavar="METRICS_JSON",
        help="two or more reports/*_metrics.json files, in comparison order",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="PATH",
        help="output path (default: <reports_dir>/cost_quality.json)",
    )
    args = parser.parse_args(argv)

    try:
        paths = [Path(item) for item in cast(Sequence[Path], args.runs)]
        out_arg = cast(Path | None, args.out)
        seen: set[str] = set()
        named_runs: list[tuple[str, Mapping[str, Any]]] = []
        for path in paths:
            run = _read_eval_run(path)
            named_runs.append((_unique_variant_name(run, path.stem, seen), run))
        payload = build_cost_quality(named_runs)
        out_path = out_arg if out_arg is not None else _default_output_path()
        write_json(out_path, payload)
    except (OSError, ValueError) as error:
        print(f"obs.tradeoff: error: {error}", file=sys.stderr)
        return 2

    print(
        f"obs.tradeoff: wrote {out_path} "
        f"({len(named_runs)} variant(s), {len(named_runs) - 1} tradeoff(s))"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
