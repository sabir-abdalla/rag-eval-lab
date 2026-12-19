"""Per-stage latency instrumentation."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Final, overload

from common.io import stable_float

__all__ = [
    "DEFAULT_STAGES",
    "StageStats",
    "StageTimer",
    "Stopwatch",
    "percentile",
    "timed",
]

DEFAULT_STAGES: Final[tuple[str, ...]] = ("embed", "retrieve", "rerank", "generate")


def percentile(samples: Sequence[float], p: float) -> float:
    """Return the nearest-rank percentile of ``samples`` for ``0 < p <= 100``."""
    if not samples:
        raise ValueError("percentile() requires at least one sample")
    if not 0.0 < p <= 100.0:
        raise ValueError(f"percentile p must be in (0, 100], got {p!r}")
    ordered = sorted(float(value) for value in samples)
    for value in ordered:
        if not math.isfinite(value):
            raise ValueError(f"percentile() samples must be finite, got {value!r}")
    rank = math.ceil(p / 100.0 * len(ordered))
    index = min(max(rank, 1), len(ordered)) - 1
    return ordered[index]


@dataclass(frozen=True, slots=True)
class StageStats:
    """Aggregate statistics for one stage label (milliseconds)."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    total_ms: float

    def to_dict(self) -> dict[str, float | int]:
        """Stable, JSON-ready representation (6dp floats per schema §0)."""
        return {
            "count": self.count,
            "mean_ms": stable_float(self.mean_ms),
            "p50_ms": stable_float(self.p50_ms),
            "p95_ms": stable_float(self.p95_ms),
            "total_ms": stable_float(self.total_ms),
        }


def _validate_stage(stage: str) -> str:
    if not isinstance(stage, str):
        raise TypeError(f"stage label must be a string, got {type(stage).__name__}")
    label = stage.strip()
    if not label:
        raise ValueError("stage label must be a non-empty string")
    return label


def _validate_elapsed(elapsed_ms: float) -> float:
    value = float(elapsed_ms)
    if not math.isfinite(value):
        raise ValueError(f"elapsed_ms must be finite, got {value!r}")
    if value < 0.0:
        raise ValueError(f"elapsed_ms must be >= 0, got {value!r}")
    return value


class StageTimer:
    """Collects named stage timings for one run (or one ablation)."""

    __slots__ = ("_samples",)

    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = {}

    def record(self, stage: str, elapsed_ms: float) -> None:
        """Record an externally measured duration (milliseconds) for ``stage``."""
        label = _validate_stage(stage)
        value = _validate_elapsed(elapsed_ms)
        self._samples.setdefault(label, []).append(value)

    @contextmanager
    def timed(self, stage: str) -> Iterator[None]:
        """Context manager that times the block into ``stage``."""
        label = _validate_stage(stage)
        started = time.perf_counter()
        try:
            yield
        finally:
            self.record(label, (time.perf_counter() - started) * 1000.0)

    def summary(self) -> dict[str, StageStats]:
        """Per-stage statistics, ordered by stage name."""
        summary: dict[str, StageStats] = {}
        for stage in sorted(self._samples):
            values = self._samples[stage]
            summary[stage] = StageStats(
                count=len(values),
                mean_ms=sum(values) / len(values),
                p50_ms=percentile(values, 50.0),
                p95_ms=percentile(values, 95.0),
                total_ms=sum(values),
            )
        return summary

    def to_dict(self) -> dict[str, Any]:
        """Stable, JSON-ready snapshot: ``{"stages": ..., "event_count", "total_ms"}``."""
        summary = self.summary()
        return {
            "stages": {stage: stats.to_dict() for stage, stats in summary.items()},
            "event_count": sum(stats.count for stats in summary.values()),
            "total_ms": stable_float(sum(stats.total_ms for stats in summary.values())),
        }


class Stopwatch(AbstractContextManager["Stopwatch"]):
    """A span whose elapsed milliseconds are readable once the block has exited."""

    __slots__ = ("_elapsed_ms", "_started_at")

    def __init__(self) -> None:
        self._started_at: float | None = None
        self._elapsed_ms: float | None = None

    def __enter__(self) -> Stopwatch:
        if self._started_at is not None:
            raise RuntimeError("a Stopwatch cannot be re-entered")
        self._started_at = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._started_at is None:
            raise RuntimeError("a Stopwatch must be entered before it is exited")
        self._elapsed_ms = (time.perf_counter() - self._started_at) * 1000.0

    @property
    def elapsed_ms(self) -> float:
        """Milliseconds measured by the completed block."""
        if self._elapsed_ms is None:
            raise RuntimeError("Stopwatch.elapsed_ms is only available after the block exits")
        return self._elapsed_ms


@overload
def timed(stage: str, /) -> Stopwatch: ...


@overload
def timed(timer: StageTimer, stage: str, /) -> AbstractContextManager[None]: ...


def timed(
    timer: StageTimer | str, stage: str | None = None
) -> Stopwatch | AbstractContextManager[None]:
    """Time a block, either into ``timer`` or as a standalone :class:`Stopwatch`."""
    if isinstance(timer, StageTimer):
        if stage is None:
            raise TypeError("timed(timer, stage) requires a stage label")
        return timer.timed(stage)
    if not isinstance(timer, str):
        raise TypeError(
            f"timed() expects a stage label or a StageTimer, got {type(timer).__name__}"
        )
    if stage is not None:
        raise TypeError("timed(stage) accepts exactly one stage label, not two")
    return Stopwatch()
