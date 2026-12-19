"""Configuration surface."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from common.types import Strategy

__all__ = ["REPO_ROOT", "Settings", "get_settings", "reset_settings_cache"]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_FILE = REPO_ROOT / "config" / "settings.yaml"

LLMProviderName = Literal["deterministic", "openai", "ollama"]
EmbeddingProviderName = Literal["hashing", "sentence_transformers", "openai"]
RerankProviderName = Literal["lexical", "bge", "cohere"]

LLM_PROVIDERS: tuple[str, ...] = ("deterministic", "openai", "ollama")
EMBEDDING_PROVIDERS: tuple[str, ...] = ("hashing", "sentence_transformers", "openai")
RERANK_PROVIDERS: tuple[str, ...] = ("lexical", "bge", "cohere")

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return dict(cast(dict[str, Any], loaded))


class _Resolver:
    """Resolves one setting: env var, then YAML key, then the code default."""

    __slots__ = ("_env", "_yaml")

    def __init__(self, env: Mapping[str, str], yaml_values: Mapping[str, Any]) -> None:
        self._env = env
        self._yaml = yaml_values

    def _raw(self, key: str, env_name: str, default: Any) -> Any:
        raw_env = self._env.get(env_name)
        if raw_env is not None and raw_env.strip() != "":
            return raw_env
        if key in self._yaml:
            return self._yaml[key]
        return default

    def text(self, key: str, env_name: str, default: str) -> str:
        return str(self._raw(key, env_name, default)).strip()

    def integer(self, key: str, env_name: str, default: int) -> int:
        raw = self._raw(key, env_name, default)
        try:
            return int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{env_name} / {key} must be an integer, got {raw!r}") from exc

    def number(self, key: str, env_name: str, default: float) -> float:
        raw = self._raw(key, env_name, default)
        try:
            return float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{env_name} / {key} must be a number, got {raw!r}") from exc

    def flag(self, key: str, env_name: str, default: bool) -> bool:
        raw = self._raw(key, env_name, default)
        if isinstance(raw, bool):
            return raw
        value = str(raw).strip().lower()
        if value in _TRUE:
            return True
        if value in _FALSE:
            return False
        raise ValueError(f"{env_name} / {key} must be a boolean, got {raw!r}")

    def choice(self, key: str, env_name: str, default: str, allowed: tuple[str, ...]) -> str:
        value = self.text(key, env_name, default)
        if value not in allowed:
            raise ValueError(f"{env_name} must be one of {allowed}, got {value!r}")
        return value

    def path(self, key: str, env_name: str, default: Path) -> Path:
        return Path(self.text(key, env_name, str(default)))


@dataclass(frozen=True, slots=True)
class Settings:
    """Fully resolved, immutable run configuration."""

    seed: int = 42

    llm_provider: LLMProviderName = "deterministic"
    llm_model: str = "deterministic-v1"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 256

    embedding_provider: EmbeddingProviderName = "hashing"
    embedding_model: str = "hashing-256"
    embedding_dim: int = 256

    rerank_enabled: bool = True
    rerank_provider: RerankProviderName = "lexical"
    rerank_model: str = "lexical-overlap-v1"

    chunking_strategy: Strategy = Strategy.RECURSIVE
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 50

    top_k_dense: int = 10
    top_k_sparse: int = 10
    top_k_fused: int = 10
    top_k_rerank: int = 3
    rrf_k: int = 60

    judge_provider: LLMProviderName = "deterministic"

    abstention_score_floor: float = 0.0
    abstention_min_coverage: float = 0.34

    output_dir: Path = REPO_ROOT / "runs"
    corpus_dir: Path = REPO_ROOT / "data" / "raw"
    normalized_dir: Path = REPO_ROOT / "data" / "normalized"
    chunk_dir: Path = REPO_ROOT / "data" / "chunks"
    golden_path: Path = REPO_ROOT / "data" / "golden" / "qa.jsonl"
    pricing_path: Path = REPO_ROOT / "config" / "pricing.json"
    reports_dir: Path = REPO_ROOT / "reports"

    @classmethod
    def load(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        settings_file: Path | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> Settings:
        """Resolve settings from defaults, YAML, environment and explicit overrides."""
        resolve = _Resolver(
            os.environ if env is None else env,
            _load_yaml(settings_file or DEFAULT_SETTINGS_FILE),
        )
        defaults = cls()

        settings = cls(
            seed=resolve.integer("seed", "RAG_SEED", defaults.seed),
            llm_provider=cast(
                LLMProviderName,
                resolve.choice(
                    "llm_provider", "RAG_LLM_PROVIDER", defaults.llm_provider, LLM_PROVIDERS
                ),
            ),
            llm_model=resolve.text("llm_model", "RAG_LLM_MODEL", defaults.llm_model),
            llm_temperature=resolve.number(
                "llm_temperature", "RAG_LLM_TEMPERATURE", defaults.llm_temperature
            ),
            llm_max_tokens=resolve.integer(
                "llm_max_tokens", "RAG_LLM_MAX_TOKENS", defaults.llm_max_tokens
            ),
            embedding_provider=cast(
                EmbeddingProviderName,
                resolve.choice(
                    "embedding_provider",
                    "RAG_EMBEDDING_PROVIDER",
                    defaults.embedding_provider,
                    EMBEDDING_PROVIDERS,
                ),
            ),
            embedding_model=resolve.text(
                "embedding_model", "RAG_EMBEDDING_MODEL", defaults.embedding_model
            ),
            embedding_dim=resolve.integer(
                "embedding_dim", "RAG_EMBEDDING_DIM", defaults.embedding_dim
            ),
            rerank_enabled=resolve.flag(
                "rerank_enabled", "RERANK_ENABLED", defaults.rerank_enabled
            ),
            rerank_provider=cast(
                RerankProviderName,
                resolve.choice(
                    "rerank_provider", "RERANK_PROVIDER", defaults.rerank_provider, RERANK_PROVIDERS
                ),
            ),
            rerank_model=resolve.text("rerank_model", "RERANK_MODEL", defaults.rerank_model),
            chunking_strategy=Strategy(
                resolve.choice(
                    "chunking_strategy",
                    "RAG_CHUNKING_STRATEGY",
                    defaults.chunking_strategy.value,
                    ("fixed", "recursive", "semantic"),
                )
            ),
            chunk_size_tokens=resolve.integer(
                "chunk_size_tokens", "RAG_CHUNK_SIZE_TOKENS", defaults.chunk_size_tokens
            ),
            chunk_overlap_tokens=resolve.integer(
                "chunk_overlap_tokens", "RAG_CHUNK_OVERLAP_TOKENS", defaults.chunk_overlap_tokens
            ),
            top_k_dense=resolve.integer("top_k_dense", "RAG_TOP_K_DENSE", defaults.top_k_dense),
            top_k_sparse=resolve.integer("top_k_sparse", "RAG_TOP_K_SPARSE", defaults.top_k_sparse),
            top_k_fused=resolve.integer("top_k_fused", "RAG_TOP_K_FUSED", defaults.top_k_fused),
            top_k_rerank=resolve.integer("top_k_rerank", "RAG_TOP_K_RERANK", defaults.top_k_rerank),
            rrf_k=resolve.integer("rrf_k", "RAG_RRF_K", defaults.rrf_k),
            judge_provider=cast(
                LLMProviderName,
                resolve.choice(
                    "judge_provider", "RAG_JUDGE_PROVIDER", defaults.judge_provider, LLM_PROVIDERS
                ),
            ),
            abstention_score_floor=resolve.number(
                "abstention_score_floor",
                "RAG_ABSTENTION_SCORE_FLOOR",
                defaults.abstention_score_floor,
            ),
            abstention_min_coverage=resolve.number(
                "abstention_min_coverage",
                "RAG_ABSTENTION_MIN_COVERAGE",
                defaults.abstention_min_coverage,
            ),
            output_dir=resolve.path("output_dir", "RAG_OUTPUT_DIR", defaults.output_dir),
            corpus_dir=resolve.path("corpus_dir", "RAG_CORPUS_DIR", defaults.corpus_dir),
            normalized_dir=resolve.path(
                "normalized_dir", "RAG_NORMALIZED_DIR", defaults.normalized_dir
            ),
            chunk_dir=resolve.path("chunk_dir", "RAG_CHUNK_DIR", defaults.chunk_dir),
            golden_path=resolve.path("golden_path", "RAG_GOLDEN_PATH", defaults.golden_path),
            pricing_path=resolve.path("pricing_path", "RAG_PRICING_PATH", defaults.pricing_path),
            reports_dir=resolve.path("reports_dir", "RAG_REPORTS_DIR", defaults.reports_dir),
        )

        if overrides:
            known = {f.name for f in cls.__dataclass_fields__.values()}
            unknown = set(overrides) - known
            if unknown:
                raise ValueError(f"unknown settings override(s): {sorted(unknown)}")
            settings = replace(settings, **overrides)
        settings.validate()
        return settings

    def validate(self) -> None:
        """Reject configurations that would silently produce meaningless results."""
        for name in ("top_k_dense", "top_k_sparse", "top_k_fused", "top_k_rerank"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.embedding_dim < 8:
            raise ValueError("embedding_dim must be >= 8")
        if self.chunk_size_tokens < 32:
            raise ValueError("chunk_size_tokens must be >= 32")
        if not 0 <= self.chunk_overlap_tokens < self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be in [0, chunk_size_tokens)")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if not 0.0 <= self.abstention_min_coverage <= 1.0:
            raise ValueError("abstention_min_coverage must be in [0, 1]")
        if self.abstention_score_floor < 0.0:
            raise ValueError("abstention_score_floor must be >= 0")

    def as_cache_key(self) -> dict[str, Any]:
        """Config subset that defines run identity (excludes paths and output dir)."""
        return {
            "seed": self.seed,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_temperature": self.llm_temperature,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "rerank_enabled": self.rerank_enabled,
            "rerank_provider": self.rerank_provider,
            "rerank_model": self.rerank_model,
            "chunking_strategy": self.chunking_strategy.value,
            "chunk_size_tokens": self.chunk_size_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "top_k_dense": self.top_k_dense,
            "top_k_sparse": self.top_k_sparse,
            "top_k_fused": self.top_k_fused,
            "top_k_rerank": self.top_k_rerank,
            "rrf_k": self.rrf_k,
            "judge_provider": self.judge_provider,
            "abstention_score_floor": self.abstention_score_floor,
            "abstention_min_coverage": self.abstention_min_coverage,
        }

    def as_eval_config(self) -> dict[str, Any]:
        """The ``config`` block embedded in ``reports/*_metrics.json``."""
        return dict(self.as_cache_key())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, resolved once from the real environment."""
    return Settings.load()


def reset_settings_cache() -> None:
    """Drop the cached settings (tests and CLI flag parsing use this)."""
    get_settings.cache_clear()
