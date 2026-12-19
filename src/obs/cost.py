"""Token accounting and cost estimation from ``config/pricing.json``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar, cast

from common.io import read_json

__all__ = [
    "CostBreakdown",
    "EmbeddingRates",
    "LlmRates",
    "Pricing",
    "RerankRates",
    "TokenUsage",
    "UnknownModelError",
    "estimate_cost",
    "load_pricing",
    "round_money",
]

PER_1K = 1000.0
MONEY_DECIMALS = 8

T = TypeVar("T")


def round_money(value: float) -> float:
    """Round USD to 8dp and collapse ``-0.0`` so serialized artifacts are stable."""
    rounded = round(float(value), MONEY_DECIMALS)
    return 0.0 if rounded == 0.0 else rounded


class UnknownModelError(ValueError):
    """Raised when a model has no entry in the price table."""

    def __init__(
        self,
        *,
        category: str,
        model: str,
        known: Sequence[str],
        source: str,
    ) -> None:
        self.category = category
        self.model = model
        self.known = tuple(sorted(known))
        self.source = source
        known_text = ", ".join(self.known) if self.known else "<none>"
        super().__init__(
            f"unknown {category} model {model!r}: no price in {source} "
            f"(priced {category} models: {known_text}). "
            f"Add the model to config/pricing.json; refusing to report a cost of 0.0."
        )


@dataclass(frozen=True, slots=True)
class LlmRates:
    """USD per 1,000 input/output tokens."""

    input_per_1k: float
    output_per_1k: float


@dataclass(frozen=True, slots=True)
class EmbeddingRates:
    """USD per 1,000 embedding tokens."""

    per_1k_tokens: float


@dataclass(frozen=True, slots=True)
class RerankRates:
    """USD per 1,000 query-document pairs."""

    per_1k_pairs: float


@dataclass(frozen=True, slots=True)
class Pricing:
    """Validated price table plus the path it came from (used in error messages)."""

    llm: Mapping[str, LlmRates]
    embedding: Mapping[str, EmbeddingRates]
    rerank: Mapping[str, RerankRates]
    source: str = "<in-memory pricing>"

    @classmethod
    def from_mapping(
        cls, payload: Mapping[str, Any], *, source: str = "<in-memory pricing>"
    ) -> Pricing:
        """Build and validate a :class:`Pricing` from already-decoded JSON."""
        llm_section = _section(payload, "llm", source)
        embedding_section = _section(payload, "embedding", source)
        rerank_section = _section(payload, "rerank", source)

        llm = {
            model: LlmRates(
                input_per_1k=_rate(entry, "input_per_1k", "llm", model, source),
                output_per_1k=_rate(entry, "output_per_1k", "llm", model, source),
            )
            for model, entry in _entries(llm_section, "llm", source).items()
        }
        embedding = {
            model: EmbeddingRates(
                per_1k_tokens=_rate(entry, "per_1k_tokens", "embedding", model, source)
            )
            for model, entry in _entries(embedding_section, "embedding", source).items()
        }
        rerank = {
            model: RerankRates(per_1k_pairs=_rate(entry, "per_1k_pairs", "rerank", model, source))
            for model, entry in _entries(rerank_section, "rerank", source).items()
        }
        if not llm:
            raise ValueError(f"{source}: 'llm' price table is empty")
        if not embedding:
            raise ValueError(f"{source}: 'embedding' price table is empty")
        if not rerank:
            raise ValueError(f"{source}: 'rerank' price table is empty")
        return cls(llm=llm, embedding=embedding, rerank=rerank, source=source)


def _section(payload: Mapping[str, Any], key: str, source: str) -> Mapping[str, Any]:
    section = payload.get(key)
    if not isinstance(section, Mapping):
        raise ValueError(f"{source}: missing or invalid {key!r} pricing section")
    return cast(Mapping[str, Any], section)


def _entries(
    section: Mapping[str, Any], category: str, source: str
) -> Mapping[str, Mapping[str, Any]]:
    entries: dict[str, Mapping[str, Any]] = {}
    for model, entry in section.items():
        if not isinstance(model, str):
            raise ValueError(f"{source}: {category} model name must be a string, got {model!r}")
        if not isinstance(entry, Mapping):
            raise ValueError(f"{source}: pricing entry {category}.{model} must be an object")
        entries[model] = cast(Mapping[str, Any], entry)
    return entries


def _rate(
    entry: Mapping[str, Any],
    field: str,
    category: str,
    model: str,
    source: str,
) -> float:
    raw = entry.get(field)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            f"{source}: pricing entry {category}.{model}.{field} must be a number, got {raw!r}"
        )
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"{source}: pricing entry {category}.{model}.{field} must be finite and >= 0, "
            f"got {value!r}"
        )
    return value


def load_pricing(path: Path | str) -> Pricing:
    """Load ``config/pricing.json`` (or a compatible file) into a validated table."""
    pricing_path = Path(path)
    payload = read_json(pricing_path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{pricing_path}: expected a JSON object at the top level")
    return Pricing.from_mapping(
        cast(Mapping[str, Any], payload),
        source=str(pricing_path),
    )


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Token and pair counts for one query (defaults make sparse usage easy to build)."""

    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    rerank_pairs: int = 0

    def __post_init__(self) -> None:
        for field in ("input_tokens", "output_tokens", "embedding_tokens", "rerank_pairs"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"TokenUsage.{field} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"TokenUsage.{field} must be >= 0, got {value}")


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """USD cost for one query, in the cost buckets."""

    embedding_usd: float
    input_usd: float
    output_usd: float
    rerank_usd: float
    total_usd: float

    def __post_init__(self) -> None:
        expected = round_money(
            self.embedding_usd + self.input_usd + self.output_usd + self.rerank_usd
        )
        if round_money(self.total_usd) != expected:
            raise ValueError(
                f"CostBreakdown.total_usd ({self.total_usd!r}) must equal "
                f"embedding + input + output + rerank ({expected!r})"
            )

    def to_dict(self) -> dict[str, float]:
        """Stable JSON-ready form, 8dp per the money convention."""
        return {
            "embedding_usd": round_money(self.embedding_usd),
            "input_usd": round_money(self.input_usd),
            "output_usd": round_money(self.output_usd),
            "rerank_usd": round_money(self.rerank_usd),
            "total_usd": round_money(self.total_usd),
        }


def _lookup(rates: Mapping[str, T], model: str, category: str, pricing: Pricing) -> T:
    try:
        return rates[model]
    except KeyError:
        raise UnknownModelError(
            category=category,
            model=model,
            known=tuple(rates),
            source=pricing.source,
        ) from None


def estimate_cost(
    usage: TokenUsage,
    *,
    model: str,
    embedding_model: str,
    rerank_model: str,
    pricing: Pricing,
) -> CostBreakdown:
    """Price one query's usage against ``pricing``."""
    llm_rates = _lookup(pricing.llm, model, "llm", pricing)
    embedding_rates = _lookup(pricing.embedding, embedding_model, "embedding", pricing)
    rerank_rates = _lookup(pricing.rerank, rerank_model, "rerank", pricing)

    embedding_usd = round_money(usage.embedding_tokens / PER_1K * embedding_rates.per_1k_tokens)
    input_usd = round_money(usage.input_tokens / PER_1K * llm_rates.input_per_1k)
    output_usd = round_money(usage.output_tokens / PER_1K * llm_rates.output_per_1k)
    rerank_usd = round_money(usage.rerank_pairs / PER_1K * rerank_rates.per_1k_pairs)
    total_usd = round_money(embedding_usd + input_usd + output_usd + rerank_usd)

    return CostBreakdown(
        embedding_usd=embedding_usd,
        input_usd=input_usd,
        output_usd=output_usd,
        rerank_usd=rerank_usd,
        total_usd=total_usd,
    )
