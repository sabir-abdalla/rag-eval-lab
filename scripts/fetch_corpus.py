"""Fetch and pin the public corpus used by the corpus pipeline."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import ssl
import sys
import tarfile
import urllib.error
import urllib.request
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = REPO_ROOT / "data" / "raw"
MANIFEST_NAME = "manifest.json"

REPO_SLUG = "fastapi/fastapi"

CORPUS_PARTS: tuple[tuple[str, str, str], ...] = (
    ("docs/en/docs/", ".md", "docs/en/"),
    ("docs_src/", ".py", ""),
)
USER_AGENT = "rag-eval-lab-corpus-fetcher/1.0"
_MAX_BYTES = 192 * 1024 * 1024


MIN_PY_CODE_LINES = 10


class CorpusError(RuntimeError):
    """Raised when the corpus cannot be fetched or fails verification."""


def _is_cert_error(exc: BaseException) -> bool:
    reason = getattr(exc, "reason", exc)
    return isinstance(reason, ssl.SSLCertVerificationError) or (
        "CERTIFICATE_VERIFY_FAILED" in str(exc)
    )


def _certifi_context() -> ssl.SSLContext | None:
    """CA bundle fallback for hosts whose Windows cert store lacks an intermediate."""
    try:
        import certifi
    except ImportError:  # pragma: no cover - certifi ships with requests/pip
        return None
    return ssl.create_default_context(cafile=certifi.where())


def _open(url: str, timeout: float, context: ssl.SSLContext | None) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout, context=context) as handle:
        payload = handle.read(_MAX_BYTES + 1)
    if len(payload) > _MAX_BYTES:
        raise CorpusError(f"response from {url} exceeded {_MAX_BYTES} bytes")
    return bytes(payload)


def _request(url: str, *, timeout: float = 60.0) -> bytes:
    """GET ``url``, retrying once against the ``certifi`` bundle on a trust failure."""
    try:
        return _open(url, timeout, None)
    except urllib.error.URLError as exc:
        if not _is_cert_error(exc):
            raise
        context = _certifi_context()
        if context is None:
            raise
        print("note: system certificate store rejected the chain; retrying with certifi")
        return _open(url, timeout, context)


def resolve_commit(ref: str = "master", *, timeout: float = 30.0) -> str:
    """Resolve a branch/tag name to a full commit SHA via the GitHub API."""
    url = f"https://api.github.com/repos/{REPO_SLUG}/commits/{ref}"
    try:
        payload = json.loads(_request(url, timeout=timeout).decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError) as exc:
        raise CorpusError(f"cannot reach GitHub to resolve {ref!r}: {exc}") from exc
    sha = payload.get("sha") if isinstance(payload, dict) else None
    if not isinstance(sha, str) or len(sha) != 40:
        raise CorpusError(f"unexpected commit payload for {ref!r}: {str(payload)[:200]}")
    return sha


def _substantive_python(payload: bytes) -> bool:
    """True when a code example has at least ``MIN_PY_CODE_LINES`` non-comment lines."""
    text = payload.decode("utf-8", errors="replace")
    code_lines = sum(
        1 for line in text.splitlines() if line.strip() and not line.strip().startswith("#")
    )
    return code_lines >= MIN_PY_CODE_LINES


def download_documents(commit: str, *, timeout: float = 300.0) -> dict[str, bytes]:
    """Download the tarball at ``commit`` and return ``{relpath: bytes}``."""
    url = f"https://codeload.github.com/{REPO_SLUG}/tar.gz/{commit}"
    try:
        blob = _request(url, timeout=timeout)
    except urllib.error.URLError as exc:
        raise CorpusError(f"cannot download corpus tarball: {exc}") from exc

    documents: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            parts = member.name.split("/", 1)
            if len(parts) != 2:
                continue
            inner = parts[1]
            matched: tuple[str, str] | None = None
            for prefix, suffix, root in CORPUS_PARTS:
                if inner.startswith(prefix) and inner.endswith(suffix):
                    matched = (prefix, root)
                    break
            if matched is None:
                continue
            _prefix, root = matched

            if ".." in Path(inner).parts:
                continue
            handle = archive.extractfile(member)
            if handle is None:  # pragma: no cover - defensive
                continue
            payload = handle.read()
            if inner.endswith(".py") and not _substantive_python(payload):
                continue
            relpath = inner[len(root) :] if root else inner
            documents[relpath] = payload

    if not documents:
        raise CorpusError(f"no matching documents found in {REPO_SLUG}@{commit}")
    return documents


def _write_manifest(dest: Path, manifest: dict[str, object]) -> None:
    path = dest / MANIFEST_NAME
    text = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _read_manifest(dest: Path) -> dict[str, object] | None:
    path = dest / MANIFEST_NAME
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CorpusError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(loaded, dict):
        raise CorpusError(f"{path} must contain a JSON object")
    return loaded


def _commit_of(manifest: dict[str, object]) -> str:
    """Read the pinned commit SHA from a manifest, with a helpful error when damaged."""
    commit = manifest.get("commit")
    if not isinstance(commit, str) or len(commit) != 40:
        raise CorpusError(f"manifest has no valid 'commit' field: {commit!r}")
    return commit


def _recorded_files(manifest: dict[str, object]) -> dict[str, str]:
    recorded = manifest.get("files")
    if not isinstance(recorded, dict):
        raise CorpusError("manifest 'files' entry is not an object")
    return {str(key): str(value) for key, value in recorded.items()}


def _iter_files(dest: Path) -> Iterable[Path]:
    suffixes = {suffix for _prefix, suffix, _root in CORPUS_PARTS}
    for path in sorted(dest.rglob("*")):
        if path.is_file() and path.suffix in suffixes:
            yield path


def verify(dest: Path) -> tuple[int, list[str]]:
    """Check every recorded digest, and that no unrecorded file appeared."""
    manifest = _read_manifest(dest)
    if manifest is None:
        return 0, [f"no {MANIFEST_NAME} in {dest}; run the fetcher first"]
    recorded = _recorded_files(manifest)

    problems: list[str] = []
    for relpath, expected in sorted(recorded.items()):
        path = dest / relpath
        if not path.is_file():
            problems.append(f"missing: {relpath}")
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            problems.append(f"digest mismatch: {relpath}")

    present = {str(p.relative_to(dest)).replace(os.sep, "/") for p in _iter_files(dest)}
    problems.extend(f"unexpected file: {extra}" for extra in sorted(present - set(recorded)))
    return len(recorded), problems


def fetch(
    dest: Path, *, ref: str = "master", force: bool = False, repin: bool = False
) -> dict[str, object]:
    """Fetch the corpus, or reuse the pinned copy when it verifies."""
    dest.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest(dest)

    if manifest is not None and not force and not repin:
        count, problems = verify(dest)
        if not problems:
            print(f"corpus already pinned at {_commit_of(manifest)[:12]} ({count} files) - ok")
            return manifest
        if not any(p.startswith(("missing", "digest")) for p in problems):
            raise CorpusError("corpus verification failed:\n  " + "\n  ".join(problems))
        print(f"corpus incomplete ({len(problems)} issue(s)); re-fetching at pinned commit")

    commit = resolve_commit(ref) if repin or manifest is None else _commit_of(manifest)

    print(f"fetching {REPO_SLUG}@{commit[:12]} ...")
    documents = download_documents(commit)

    for old in _iter_files(dest):
        old.unlink()

    files: dict[str, str] = {}
    for relpath, payload in sorted(documents.items()):
        target = dest / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        files[relpath] = hashlib.sha256(payload).hexdigest()

    total_bytes = sum(len(payload) for payload in documents.values())
    by_format = {
        "markdown": sum(1 for name in files if name.endswith(".md")),
        "python": sum(1 for name in files if name.endswith(".py")),
    }
    new_manifest: dict[str, object] = {
        "schema_version": "1.0",
        "source": f"https://github.com/{REPO_SLUG}",
        "license": "MIT",
        "commit": commit,
        "corpus_parts": [
            {"prefix": prefix, "suffix": suffix, "root": root}
            for prefix, suffix, root in CORPUS_PARTS
        ],
        "file_count": len(files),
        "file_count_by_format": by_format,
        "total_bytes": total_bytes,
        "corpus_sha256": hashlib.sha256(
            "".join(f"{name}:{digest}\n" for name, digest in sorted(files.items())).encode("utf-8")
        ).hexdigest(),
        "fetched_at": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "files": files,
    }
    _write_manifest(dest, new_manifest)
    print(f"pinned {len(files)} files ({total_bytes / 1024:.0f} KiB) at {commit[:12]}")
    print(f"  markdown={by_format['markdown']} python={by_format['python']}")
    return new_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and pin the public corpus used by the corpus pipeline.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="corpus directory")
    parser.add_argument("--ref", default="master", help="git ref to resolve when pinning")
    parser.add_argument("--force", action="store_true", help="re-download at the pinned commit")
    parser.add_argument("--repin", action="store_true", help="resolve --ref and move the pin")
    parser.add_argument("--verify", action="store_true", help="offline integrity check only")
    args = parser.parse_args(argv)

    try:
        if args.verify:
            count, problems = verify(args.dest)
            if problems:
                print(f"FAIL: {len(problems)} problem(s) across {count} recorded file(s)")
                for problem in problems[:20]:
                    print(f"  - {problem}")
                return 1
            print(f"OK: {count} file(s) verified against {args.dest / MANIFEST_NAME}")
            return 0
        fetch(args.dest, ref=args.ref, force=args.force, repin=args.repin)
        return 0
    except CorpusError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
