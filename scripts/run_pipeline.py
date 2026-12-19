"""End-to-end pipeline: corpus → chunks → retrieval → generation → evaluation → reports."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import Settings
from common.io import (
    canonical_hash,
    ensure_dir,
    read_json,
    write_json,
    write_models,
)
from common.types import Strategy, sha256_text

DETERMINISTIC_TIMESTAMP = "1970-01-01T00:00:00Z"


def _load_or_build_documents(settings: Settings) -> tuple[list[Any], dict[str, str]]:
    """Load the corpus (via ingest), persisting the normalised form when it is missing."""
    from ingest.ingest import load_corpus, write_documents

    manifest_path = settings.corpus_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"corpus manifest not found at {manifest_path}; run "
            "`python -m scripts.fetch_corpus` first"
        )

    documents = load_corpus(settings.corpus_dir)
    if not documents:
        raise RuntimeError(f"no documents loaded from {settings.corpus_dir}")

    normalized = settings.normalized_dir / "documents.jsonl"
    write_documents(documents, normalized)
    texts = {doc.doc_id: doc.text for doc in documents}
    return documents, texts


def _build_chunks(documents: list[Any], settings: Settings) -> list[Any]:
    from chunking.chunking import chunk_all

    chunks = chunk_all(
        documents,
        settings.chunking_strategy,
        seed=settings.seed,
        chunk_size_tokens=settings.chunk_size_tokens,
        chunk_overlap_tokens=settings.chunk_overlap_tokens,
    )
    if not chunks:
        raise RuntimeError("chunking produced no chunks")
    return chunks


def _null_timings(eval_run: Any) -> Any:
    """Replace every measured latency with ``None`` (determinism-gate variant)."""
    from eval.ragas_runner import LatencyMs

    blank = LatencyMs(embed=None, retrieve=None, rerank=None, generate=None, total=None)
    return replace(
        eval_run,
        per_query=tuple(replace(query, latency_ms=blank) for query in eval_run.per_query),
    )


def _corpus_identity(settings: Settings) -> dict[str, Any]:
    """Provenance: which corpus produced this run."""
    manifest_path = settings.corpus_dir / "manifest.json"
    try:
        manifest = read_json(manifest_path)
    except (OSError, ValueError):
        return {"manifest": "unreadable", "path": str(manifest_path.name)}
    if not isinstance(manifest, dict):
        return {"manifest": "unreadable", "path": str(manifest_path.name)}
    return {
        "source": manifest.get("source"),
        "commit": manifest.get("commit"),
        "file_count": manifest.get("file_count"),
        "corpus_sha256": manifest.get("corpus_sha256"),
    }


def run(args: argparse.Namespace) -> int:
    from eval.golden import load_golden
    from eval.ragas_runner import run_evaluation
    from eval.report_writer import write_reports
    from retrieval.pipeline import RetrievalPipeline

    overrides: dict[str, Any] = {
        "seed": args.seed,
        "output_dir": args.out,
        "reports_dir": args.out,
    }
    if args.strategy:
        overrides["chunking_strategy"] = Strategy(args.strategy)
    if args.no_rerank:
        overrides["rerank_enabled"] = False
    if args.chunk_size is not None:
        overrides["chunk_size_tokens"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["chunk_overlap_tokens"] = args.chunk_overlap
    if args.llm_provider:
        overrides["llm_provider"] = args.llm_provider
        overrides["judge_provider"] = args.llm_provider

    settings = Settings.load(overrides=overrides)
    out_dir = ensure_dir(Path(args.out))

    generated_at = (
        datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        if args.timestamp == "now"
        else DETERMINISTIC_TIMESTAMP
    )

    print(
        f"[pipeline] seed={settings.seed} strategy={settings.chunking_strategy.value} "
        f"rerank={settings.rerank_enabled} out={out_dir}"
    )

    documents, texts = _load_or_build_documents(settings)
    print(f"[pipeline] documents: {len(documents)}")

    chunks = _build_chunks(documents, settings)
    chunk_path = settings.chunk_dir / f"{settings.chunking_strategy.value}.jsonl"
    write_models(chunk_path, chunks)
    print(f"[pipeline] chunks: {len(chunks)} -> {chunk_path}")

    pipeline = RetrievalPipeline.build(chunks, settings=settings)
    golden = load_golden(settings.golden_path, documents=texts, chunks=chunks)
    print(
        f"[pipeline] golden: {len(golden.questions)} questions, "
        f"{len(golden.coverage_gaps)} coverage gap(s)"
    )

    eval_run = run_evaluation(
        golden, pipeline, settings, label=args.label, generated_at=generated_at
    )
    if args.no_timings:
        eval_run = _null_timings(eval_run)

    write_reports(eval_run, out_dir)
    payload = eval_run.to_dict()

    manifest = {
        "schema_version": "1.0",
        "run_id": payload.get("run_id"),
        "label": args.label,
        "seed": settings.seed,
        "generated_at": generated_at,
        "deterministic": bool(args.no_timings),
        "config": settings.as_cache_key(),
        "corpus": _corpus_identity(settings),
        "counts": {
            "documents": len(documents),
            "chunks": len(chunks),
            "questions": len(golden.questions),
            "coverage_gaps": len(golden.coverage_gaps),
        },
        "chunking": {
            "strategy": settings.chunking_strategy.value,
            "chunk_size_tokens": settings.chunk_size_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            "chunks_sha256": sha256_text("".join(chunk.chunk_id for chunk in chunks)),
        },
        "config_hash": canonical_hash(settings.as_cache_key())[:10],
    }
    write_json(out_dir / "run_manifest.json", manifest)

    if args.dump_chunks:
        write_models(out_dir / "chunks.jsonl", chunks)

    overall = payload.get("overall", {})
    print(
        "[pipeline] overall: "
        + ", ".join(
            f"{name}={overall.get(name)}"
            for name in (
                "faithfulness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
                "abstention_accuracy",
            )
        )
    )
    print(f"[pipeline] wrote {out_dir / (args.label + '_metrics.json')} and eval_report.md")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the full RAG pipeline and evaluate it.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--label", default="baseline", help="report label (default: baseline)")
    parser.add_argument(
        "--strategy", choices=[s.value for s in Strategy], default=None, help="chunking strategy"
    )
    parser.add_argument("--no-rerank", action="store_true", help="disable reranking (ablation)")
    parser.add_argument("--chunk-size", type=int, default=None, help="chunk size in tokens")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="chunk overlap in tokens")
    parser.add_argument(
        "--llm-provider", choices=["deterministic", "openai", "ollama"], default=None
    )
    parser.add_argument(
        "--no-timings",
        action="store_true",
        help="null all measured latency so output is byte-reproducible (gate mode)",
    )
    parser.add_argument(
        "--timestamp",
        choices=["fixed", "now"],
        default="fixed",
        help="'fixed' uses a sentinel so runs are reproducible; 'now' uses the clock",
    )
    parser.add_argument("--dump-chunks", action="store_true", help="also write chunks.jsonl")
    args = parser.parse_args(argv)

    try:
        return run(args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
