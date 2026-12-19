"""LLM transport layer."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from llm.tokenizer import count_tokens

__all__ = [
    "Completion",
    "LLMClient",
    "OllamaClient",
    "OpenAICompatClient",
    "get_llm_client",
]

_MAX_ATTEMPTS = 3
_BACKOFF_SECONDS = (0.5, 1.5, 4.0)
_OLLAMA_DEFAULT_HOST = "http://localhost:11434"


@dataclass(frozen=True, slots=True)
class Completion:
    """One model response plus the token counts needed for costing."""

    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@runtime_checkable
class LLMClient(Protocol):
    """Minimal text-completion surface shared by every backend."""

    @property
    def name(self) -> str: ...

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Completion: ...


class OpenAICompatClient:
    """Any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI, DeepSeek, vLLM…)."""

    def __init__(self, model: str) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "RAG_LLM_PROVIDER=openai requires the 'openai' extra: pip install -e \".[openai]\""
            ) from exc
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; refusing to call a hosted model")
        self._client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
        self._model = model

    @property
    def name(self) -> str:
        return self._model

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Completion:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                latency_ms = (time.perf_counter() - started) * 1000.0
                choice = response.choices[0]
                usage = response.usage
                text = choice.message.content or ""
                return Completion(
                    text=text,
                    model=self._model,
                    provider="openai",
                    input_tokens=int(getattr(usage, "prompt_tokens", 0) or count_tokens(prompt)),
                    output_tokens=int(getattr(usage, "completion_tokens", 0) or count_tokens(text)),
                    latency_ms=latency_ms,
                )
            except Exception as exc:
                last_error = exc
                if attempt + 1 < _MAX_ATTEMPTS:
                    time.sleep(_BACKOFF_SECONDS[attempt])
        raise RuntimeError(
            f"LLM call failed after {_MAX_ATTEMPTS} attempts: {last_error}"
        ) from last_error


class OllamaClient:
    """Local Ollama via plain HTTP; no extra dependency."""

    def __init__(self, model: str, host: str | None = None) -> None:
        self._model = model
        self._host = (host or os.environ.get("OLLAMA_HOST") or _OLLAMA_DEFAULT_HOST).rstrip("/")

    @property
    def name(self) -> str:
        return self._model

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Completion:
        payload = {
            "model": self._model,
            "prompt": prompt,
            "system": system or "",
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }

        parsed = urllib.parse.urlparse(self._host)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise RuntimeError(f"OLLAMA_HOST must be an http(s) URL, got {self._host!r}")
        request = urllib.request.Request(
            f"{self._host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=120) as handle:  # nosec B310
                body = json.loads(handle.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"cannot reach Ollama at {self._host}; is it running? ({exc})"
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        text = str(body.get("response", ""))
        return Completion(
            text=text,
            model=self._model,
            provider="ollama",
            input_tokens=count_tokens(system or "") + count_tokens(prompt),
            output_tokens=count_tokens(text),
            latency_ms=latency_ms,
        )


def get_llm_client(provider: str, model: str) -> LLMClient | None:
    """Return the client for ``provider``, or ``None`` for the offline provider."""
    if provider == "deterministic":
        return None
    if provider == "openai":
        return OpenAICompatClient(model)
    if provider == "ollama":
        return OllamaClient(model)
    raise ValueError(f"unknown LLM provider: {provider!r}")
