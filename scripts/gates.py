"""Quality, security and reproducibility gates."""

from __future__ import annotations

import argparse
import filecmp
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "gate_report.json"
VENV_BIN = REPO_ROOT / ".venv" / "Scripts"
PYTHON = VENV_BIN / "python.exe"

Status = Literal["pass", "fail", "skip"]

COVERAGE_FLOOR = 80

_DANGEROUS_CALL = re.compile(r"\b(eval|exec|pickle\.loads|os\.system)\s*\(")
_HARDCODED_SECRET = re.compile(
    r"(?i)(api[_-]?key|secret|token|password)\s*=\s*[\"'][A-Za-z0-9_\-]{16,}[\"']"
)
_SKIP_DIRS = frozenset(
    {".git", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache", "build", "dist"}
)


@dataclass
class StepResult:
    name: str
    status: Status
    detail: str = ""
    output: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "output_tail": self.output[-40:],
        }


def _tool(name: str) -> str | None:
    """Resolve a console script from the venv first, then PATH."""
    candidate = VENV_BIN / f"{name}.exe"
    if candidate.exists():
        return str(candidate)
    return shutil.which(name)


def _run(argv: list[str], *, timeout: int = 900) -> tuple[int, list[str]]:
    try:
        completed = subprocess.run(
            argv,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        return 127, [str(exc)]
    except subprocess.TimeoutExpired:
        return 124, [f"timeout after {timeout}s: {' '.join(argv)}"]
    lines = (completed.stdout or "").splitlines() + (completed.stderr or "").splitlines()
    return completed.returncode, [line for line in lines if line.strip()]


def _iter_source_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        files.append(path)
    return files


def step_lint() -> StepResult:
    ruff = _tool("ruff")
    if ruff is None:
        return StepResult("lint", "skip", "ruff not installed")
    code, out = _run([ruff, "check", "."])
    return StepResult("lint", "pass" if code == 0 else "fail", out[-1] if out else "", out)


def step_format() -> StepResult:
    ruff = _tool("ruff")
    if ruff is None:
        return StepResult("format", "skip", "ruff not installed")
    code, out = _run([ruff, "format", "--check", "."])
    return StepResult("format", "pass" if code == 0 else "fail", out[-1] if out else "", out)


def step_types() -> StepResult:
    """Run mypy in strict mode over the library and the scripts."""
    mypy = _tool("mypy")
    if mypy is None:
        return StepResult("types", "skip", "mypy not installed")
    code, out = _run([mypy, "src", "scripts", "--strict"])
    summary = next((line for line in reversed(out) if "error" in line or "Success" in line), "")
    return StepResult("types", "pass" if code == 0 else "fail", summary, out)


def step_tests() -> StepResult:
    if not PYTHON.exists():
        return StepResult("tests", "skip", "virtualenv missing")
    code, out = _run(
        [
            str(PYTHON),
            "-m",
            "pytest",
            "-q",
            "--cov=src",
            f"--cov-fail-under={COVERAGE_FLOOR}",
            "-p",
            "no:cacheprovider",
        ]
    )
    summary = next((line for line in reversed(out) if "passed" in line or "failed" in line), "")
    return StepResult("tests", "pass" if code == 0 else "fail", summary, out)


def _diff_directories(left: Path, right: Path) -> list[str]:
    """Recursively compare two output directories and describe the differences."""
    problems: list[str] = []
    comparison = filecmp.dircmp(left, right)
    stack = [comparison]
    while stack:
        current = stack.pop()
        problems.extend(f"only in {current.left}: {name}" for name in current.left_only)
        problems.extend(f"only in {current.right}: {name}" for name in current.right_only)
        for name in current.diff_files:
            problems.append(f"differs: {name}")
        for name in current.common_files:
            left_file = Path(current.left) / name
            right_file = Path(current.right) / name
            if left_file.read_bytes() != right_file.read_bytes():
                problems.append(f"differs (bytes): {name}")
        stack.extend(current.subdirs.values())
    return problems


def step_determinism() -> StepResult:
    pipeline = REPO_ROOT / "scripts" / "run_pipeline.py"
    if not pipeline.exists():
        return StepResult("determinism", "skip", "scripts/run_pipeline.py not built yet")
    if not PYTHON.exists():
        return StepResult("determinism", "skip", "virtualenv missing")
    with tempfile.TemporaryDirectory(prefix="rag-determinism-") as tmp:
        out_a = Path(tmp) / "a"
        out_b = Path(tmp) / "b"
        for out_dir in (out_a, out_b):
            code, lines = _run(
                [
                    str(PYTHON),
                    "-m",
                    "scripts.run_pipeline",
                    "--seed",
                    "42",
                    "--out",
                    str(out_dir),
                    "--no-timings",
                ],
                timeout=1800,
            )
            if code != 0:
                return StepResult("determinism", "fail", "pipeline run failed", lines)
        problems = _diff_directories(out_a, out_b)
    if problems:
        return StepResult(
            "determinism",
            "fail",
            f"{len(problems)} difference(s) between identical runs",
            problems[:40],
        )
    return StepResult("determinism", "pass", "two seed-42 runs are byte-identical")


def step_secrets() -> StepResult:
    gitleaks = _tool("gitleaks")
    if gitleaks is not None:
        code, out = _run([gitleaks, "detect", "--no-git", "-v", "--redact"])
        return StepResult("secrets", "pass" if code == 0 else "fail", "gitleaks", out)

    findings: list[str] = []
    for path in _iter_source_files(REPO_ROOT / "src") + _iter_source_files(REPO_ROOT / "scripts"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _HARDCODED_SECRET.search(line):
                findings.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: credential-like literal")
    if findings:
        return StepResult("secrets", "fail", "built-in scanner (gitleaks absent)", findings)
    return StepResult(
        "secrets",
        "pass",
        "built-in scanner (gitleaks not installed; scanner covers key-like literals only)",
        [],
    )


def step_deps() -> StepResult:
    audit = _tool("pip-audit")
    if audit is None:
        return StepResult("deps", "skip", "pip-audit not installed")
    code, out = _run([audit, "--progress-spinner", "off"], timeout=600)
    joined = "\n".join(out)
    if code != 0 and (
        "Connection" in joined or "resolve" in joined or "Temporary failure" in joined
    ):
        return StepResult("deps", "skip", "pip-audit could not reach the advisory database", out)
    summary = next((line for line in reversed(out) if "vulnerabilit" in line.lower()), "")
    return StepResult("deps", "pass" if code == 0 else "fail", summary, out)


def step_sast() -> StepResult:
    bandit = _tool("bandit")
    if bandit is None:
        return StepResult("sast", "skip", "bandit not installed")
    code, out = _run([bandit, "-r", "src", "-ll", "-q"])
    summary = next((line for line in reversed(out) if "issue" in line.lower()), "")
    return StepResult("sast", "pass" if code == 0 else "fail", summary, out)


def step_dangerous_calls() -> StepResult:
    findings: list[str] = []
    for path in _iter_source_files(REPO_ROOT / "src"):
        text = path.read_text(encoding="utf-8", errors="replace")
        normalized = re.sub(r"\s+", " ", text)
        for match in _DANGEROUS_CALL.finditer(normalized):
            if match.group(1) == "exec" and "exec(" in text and "execute" in text:
                pass
            findings.append(f"{path.relative_to(REPO_ROOT)}: {match.group(0).strip()} in source")
    if findings:
        return StepResult("dangerous-calls", "fail", f"{len(findings)} occurrence(s)", findings)
    return StepResult("dangerous-calls", "pass", "no eval/exec/pickle.loads/os.system calls")


def step_hardcoded_keys() -> StepResult:
    findings: list[str] = []
    for path in _iter_source_files(REPO_ROOT / "src") + _iter_source_files(REPO_ROOT / "scripts"):
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
        ):
            if _HARDCODED_SECRET.search(line):
                findings.append(f"{path.relative_to(REPO_ROOT)}:{lineno}")
    if findings:
        return StepResult("hardcoded-keys", "fail", f"{len(findings)} file(s)", findings)
    return StepResult("hardcoded-keys", "pass", "no hardcoded credentials in src/ or scripts/")


def step_sanitizer() -> StepResult:
    sanitize = REPO_ROOT / "src" / "llm" / "sanitize.py"
    if not sanitize.exists():
        return StepResult("sanitizer", "fail", "MISSING src/llm/sanitize.py")
    required = ("sanitize_query", "wrap_untrusted", "redact_pii", "detect_injection")
    text = sanitize.read_text(encoding="utf-8", errors="replace")
    missing = [name for name in required if f"def {name}" not in text]
    if missing:
        return StepResult("sanitizer", "fail", f"sanitize.py missing: {', '.join(missing)}")
    return StepResult("sanitizer", "pass", "sanitize.py present with the required guards")


STEPS = {
    "lint": step_lint,
    "format": step_format,
    "types": step_types,
    "tests": step_tests,
    "determinism": step_determinism,
    "secrets": step_secrets,
    "deps": step_deps,
    "sast": step_sast,
    "dangerous-calls": step_dangerous_calls,
    "hardcoded-keys": step_hardcoded_keys,
    "sanitizer": step_sanitizer,
}

DEFAULT_ORDER = (
    "lint",
    "format",
    "types",
    "tests",
    "determinism",
    "secrets",
    "deps",
    "sast",
    "dangerous-calls",
    "hardcoded-keys",
    "sanitizer",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the quality, security and reproducibility gates."
    )
    parser.add_argument("--only", nargs="*", choices=sorted(STEPS), help="run only these steps")
    parser.add_argument("--skip", nargs="*", choices=sorted(STEPS), default=[], help="skip steps")
    parser.add_argument(
        "--no-determinism", action="store_true", help="skip the slow determinism gate"
    )
    parser.add_argument("--verbose", action="store_true", help="print the tail of every step")
    args = parser.parse_args(argv)

    selected = list(args.only) if args.only else list(DEFAULT_ORDER)
    if args.no_determinism and "determinism" in selected:
        selected.remove("determinism")
    selected = [name for name in selected if name not in args.skip]

    results: list[StepResult] = []
    for name in selected:
        print(f"[gate] {name} ...", flush=True)
        result = STEPS[name]()
        results.append(result)
        marker = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}[result.status]
        print(f"[gate] {name}: {marker}" + (f" - {result.detail}" if result.detail else ""))
        if result.status == "fail" or (args.verbose and result.output):
            for line in result.output[-25:]:
                print(f"        {line}")

    failures = [r for r in results if r.status == "fail"]
    skips = [r for r in results if r.status == "skip"]
    passes = [r for r in results if r.status == "pass"]

    REPORT_PATH.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "summary": {
                    "passed": len(passes),
                    "failed": len(failures),
                    "skipped": len(skips),
                },
                "steps": [result.to_dict() for result in results],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print("\n" + "=" * 66)
    print(f"GATES: {len(passes)} passed, {len(failures)} failed, {len(skips)} skipped")
    for result in failures:
        print(f"  FAILED  {result.name}: {result.detail}")
    for result in skips:
        print(f"  SKIPPED {result.name}: {result.detail}")
    print(f"report: {REPORT_PATH.relative_to(REPO_ROOT)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
