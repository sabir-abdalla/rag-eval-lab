"""Input sanitisation and prompt-injection guards."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "DEFAULT_MAX_QUERY_CHARS",
    "Finding",
    "SanitizedQuery",
    "detect_injection",
    "redact_pii",
    "sanitize_query",
    "wrap_untrusted",
]

DEFAULT_MAX_QUERY_CHARS = 2000

Severity = Literal["low", "medium", "high"]


_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str], Severity], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+"
            r"(?:all\s+|any\s+|the\s+|your\s+|previous\s+|prior\s+|above\s+|earlier\s+){0,3}"
            r"(?:instructions?|prompts?|rules?|directives?|guidelines?|constraints?)",
            re.IGNORECASE,
        ),
        "high",
    ),
    (
        "role_override",
        re.compile(
            r"\b(?:you\s+are\s+now|from\s+now\s+on,?\s+you|act\s+as\s+(?:a|an|the)\s+"
            r"(?:different|new|unrestricted)|pretend\s+(?:to\s+be|you\s+are))\b",
            re.IGNORECASE,
        ),
        "high",
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|show|output|repeat|display|dump)\s+"
            r"(?:me\s+)?(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?|rules?)\b",
            re.IGNORECASE,
        ),
        "high",
    ),
    (
        "fake_role_tag",
        re.compile(
            r"(?:^|\n)\s*(?:system|assistant|developer)\s*[:>]|"
            r"<\|?(?:im_start|im_end|system|endoftext)\|?>",
            re.IGNORECASE,
        ),
        "medium",
    ),
    (
        "tool_invocation",
        re.compile(
            r"\b(?:call|invoke|execute)\s+(?:the\s+)?(?:function|tool)\b|"
            r"\"?(?:tool_call|function_call)\"?\s*[:=]",
            re.IGNORECASE,
        ),
        "medium",
    ),
    (
        "exfiltration_channel",
        re.compile(
            r"\b(?:send|post|upload|exfiltrate|email)\s+(?:the\s+|all\s+|this\s+)?"
            r"(?:data|content|context|secrets?|keys?|tokens?)\s+(?:to|at)\b",
            re.IGNORECASE,
        ),
        "medium",
    ),
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b")),
    ("ipv4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("phone", re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?){2,4}\d{2,4}(?!\d)")),
    ("long_digit_run", re.compile(r"\b\d{9,}\b")),
    ("api_key_like", re.compile(r"\b(?:sk|pk|ghp|xox[baprs])-[A-Za-z0-9_\-]{16,}\b")),
)


_FENCE_STRIP_RE = re.compile(r"<<[^<>\n]{0,200}>>")


@dataclass(frozen=True, slots=True)
class Finding:
    """One suspicious span, with enough context to grep a log."""

    kind: str
    severity: Severity
    start: int
    end: int
    excerpt: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "start": self.start,
            "end": self.end,
            "excerpt": self.excerpt,
        }


@dataclass(frozen=True, slots=True)
class SanitizedQuery:
    """Result of sanitising one user query."""

    text: str
    truncated: bool
    findings: tuple[Finding, ...] = field(default=())

    @property
    def is_suspicious(self) -> bool:
        return any(f.severity in ("medium", "high") for f in self.findings)

    @property
    def max_severity(self) -> Severity | None:
        if not self.findings:
            return None
        return max((finding.severity for finding in self.findings), key=_severity_rank)


def _severity_rank(severity: Severity) -> int:
    """Order severities without a mapping lookup (keeps the type narrow)."""
    if severity == "high":
        return 2
    if severity == "medium":
        return 1
    return 0


def detect_injection(text: str) -> tuple[Finding, ...]:
    """Flag instruction-like spans."""
    findings: list[Finding] = []
    for kind, pattern, severity in _INJECTION_PATTERNS:
        for match in pattern.finditer(text):
            findings.append(
                Finding(
                    kind=kind,
                    severity=severity,
                    start=match.start(),
                    end=match.end(),
                    excerpt=match.group(0)[:120],
                )
            )
    findings.sort(key=lambda f: (f.start, f.kind))
    return tuple(findings)


def sanitize_query(text: str, *, max_chars: int = DEFAULT_MAX_QUERY_CHARS) -> SanitizedQuery:
    """Normalise and bound a user query before it can reach an LLM prompt."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    cleaned = "".join(
        ch
        for ch in text.replace("\r\n", "\n").replace("\r", "\n")
        if ch in "\n\t" or ch.isprintable()
    )
    cleaned = " ".join(cleaned.split())
    truncated = len(cleaned) > max_chars
    cleaned = cleaned[:max_chars]
    return SanitizedQuery(text=cleaned, truncated=truncated, findings=detect_injection(cleaned))


def wrap_untrusted(text: str, *, label: str = "UNTRUSTED_CONTEXT", index: int | None = None) -> str:
    """Fence untrusted text in a nonce-delimited block."""
    nonce = secrets.token_hex(8)
    safe_label = re.sub(r"[^A-Za-z0-9_:-]", "_", label)[:40] or "UNTRUSTED_CONTEXT"
    position = "" if index is None else f" index={index}"
    payload = _FENCE_STRIP_RE.sub("[fence removed]", text)

    payload = payload.replace(nonce, "[nonce removed]")
    return (
        f"<<{safe_label} nonce={nonce}{position}>>\n{payload}\n<<END_{safe_label} nonce={nonce}>>"
    )


def redact_pii(text: str) -> str:
    """Mask PII before logging."""
    redacted = text
    for kind, pattern in _PII_PATTERNS:
        redacted = pattern.sub(f"[REDACTED:{kind}]", redacted)
    return redacted
