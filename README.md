# rag-eval-lab

A retrieval-augmented answering system that can tell you **which stage lost the answer**, what
each stage is worth, and what it costs.

![Pipeline run, gates, chunking comparison and failure diff](reports/screenshots/demo.gif)

```bash
py -3.11 -m venv .venv && .venv/Scripts/activate
pip install -e ".[dev]"
python -m scripts.fetch_corpus                                  # one-time, pinned + checksummed
python -m scripts.run_pipeline --seed 42 --out runs/baseline    # full run + report
python -m scripts.gates                                         # 11 gates
```

Runs fully offline. No API keys, no network after the one-time corpus fetch.

[Live demo](https://sabir-abdalla.github.io/rag-eval-lab/) | [Failure analysis](reports/failure_analysis.md) | [Iteration log](reports/iteration_log.md)

---

## What this is

Most RAG demos show that retrieval *can* work. This one answers the questions a production team
actually asks: which of the four stages dropped the evidence, how much quality does each stage
buy, and where does the system still fail.

It is a pipeline **plus** an evaluation harness:

- **Pipeline** — ingest → chunk → dense + keyword retrieval → rank fusion → rerank → answer.
- **Harness** — a 40-question golden set across four question types, four metrics, per-stage
  attribution of every miss, cost/latency instrumentation, and automated gates.

```mermaid
flowchart LR
    raw["pinned corpus<br/>426 docs"] --> doc["normalised<br/>documents"]
    doc --> chunk["chunks<br/>exact offsets"]
    chunk --> dense["dense search"]
    chunk --> sparse["keyword search"]
    dense --> fuse["rank fusion"]
    sparse --> fuse
    fuse --> rerank["reranker<br/>top 3"]
    rerank --> read["reader<br/>answer or refuse"]
    rerank -.-> diag["stage diagnosis"]
    read --> score["four metrics<br/>per question type"]
    diag -.-> score
    score --> report["reports/*.json<br/>+ demo page"]
```

Three decisions shape everything below:

1. **Every model-shaped component has a deterministic offline default** (hashing embedder,
   lexical reranker, extractive reader, heuristic judge). That is what makes the reproducibility
   gate possible — two runs at the same seed are byte-identical.
2. **Chunks carry character offsets into their parent document**, and the golden set stores
   verbatim evidence anchors rather than chunk IDs. So the same dataset scores every chunking
   strategy, and "was the evidence retrieved" is an interval question.
3. **The reader is extractive**, so faithfulness is 1.0 by construction — it cannot invent a
   sentence. This rules out generation as a confound: every difference you see is a retrieval
   effect. It is a controlled condition, not a score to brag about.

---

## How it works, step by step

### Step 1 — Pin a corpus you can trust

426 documents from the FastAPI documentation at a pinned commit: 159 prose pages and 267 runnable
code examples. The manifest records the commit and a sha256 per file, so a changed corpus is
detected instead of silently moving the baseline.

```bash
python -m scripts.fetch_corpus --verify
```

![Corpus and golden set verification](reports/screenshots/07-verification.png)

### Step 2 — Normalise and chunk, keeping offsets exact

Three strategies run over the same documents: fixed-size, recursive (paragraph and heading
aware), and semantic (breakpoint at similarity drops). Every chunk stores `char_start`/`char_end`
so `doc.text[start:end] == chunk.text` holds character-exactly — a chunker that loses offsets
cannot even construct a chunk, because the type rejects it.

```bash
python -m chunking.chunk_compare
```

![Chunking strategy comparison](reports/screenshots/04-chunk-comparison.png)

The result is a **null result, reported as such**: at 512 tokens, fixed and recursive are
indistinguishable — 100% of evidence anchors fit inside a single chunk either way. Strategies only
diverge at 128 tokens, where fixed truncates 2.4% of anchors, recursive none, and semantic 4.9%.
Chunking is not where this system loses quality; ranking and answerability are.

### Step 3 — Retrieve on two independent paths, fuse, then rerank

Dense cosine over hashed embeddings, BM25 over the same token definition, Reciprocal Rank Fusion
(k=60), then a lexical reranker that scores each query-chunk pair jointly. Every stage records
which expected chunks survived and at what rank.

The deliberately weak dense path is the point: it cannot relate `HTTPBearer` to "bearer token", so
exact identifiers fragment. That is the condition under which the hybrid argument can be tested
rather than asserted.

### Step 4 — Answer, or refuse

Each query is sanitised and every retrieved block is fenced with a per-call nonce before it can
reach a prompt, so a document cannot forge an instruction boundary. The reader then either answers
from the context, with citations, or abstains when retrieval support is too weak.

### Step 5 — Score every question, segmented by type

```bash
python -m scripts.run_pipeline --seed 42 --out runs/baseline
```

![Full pipeline run](reports/screenshots/01-pipeline-run.png)

Four metrics — faithfulness, answer relevancy, context precision, context recall — computed
**per question type as well as overall**, plus `abstention_accuracy` for the unanswerable set.
That last field exists because the baseline exposed a gap: all four core metrics are `null` for
unanswerable questions, so the system's worst failure was invisible in its own report.

### Step 6 — Inspect one failure end to end

Open [`docs/demo.html`](docs/demo.html) and pick a question. This is `q025`, a synthesis question
where the evidence was retrieved and then thrown away:

![q025 reranker filtered](reports/screenshots/09-q025-reranker-filtered.png)

Keyword search found it at rank 3, rank fusion kept it at rank 7, and the reranker's top-3 cut
dropped it. Diagnosis: `reranker_filtered`, failure starts at the final stage. The page also flags
a subtlety — the expected chunk never appeared, yet the retrieved context still supports 37.5% of
the reference, because the same fact is stated on other pages.

Deep links are supported: `docs/demo.html?run=rerank_off&q=q018`.

### Step 7 — Ablate a component to price it

Same question, `q018` (exact term), with reranking on and off:

| Reranking on | Reranking off |
|---|---|
| ![q018 with reranking](reports/screenshots/10-q018-rerank-on.png) | ![q018 without reranking](reports/screenshots/11-q018-rerank-off.png) |

With reranking the evidence reaches the top 3 and recall is **1.0**. Disable it and rank fusion
leaves the chunk at rank 6, so the top-3 cut loses it and recall falls to **0.333**. Across the
whole set that ablation is worth **+0.071 recall and +0.126 on exact-term questions, for +4.83 ms**.

### Step 8 — Iterate: one hypothesis, one change, measured

The most severe failure was false confidence: the system refused only 1 of 8 unanswerable
questions. Unanswerable questions had systematically weaker retrieval support (top-1 score mean
0.541 versus 0.68–0.72), so one config value was changed — refuse below 0.56.

![Iteration 2](reports/screenshots/05-iteration2.png)

`abstention_accuracy` 0.125 → 0.625, at the cost of three answerable questions now refused and
answer relevancy down 0.060. A third iteration at 0.65 pushed abstention to 0.875 — and wrongly
refused **12 of 32** answerable questions. The cost is convex, so the shipped default stayed at
0.0 and the limitation was documented instead of tuned away.

![q036 refused in iteration 2](reports/screenshots/12-q036-iteration2.png)

One of the questions the intervention now refuses: in the baseline it was answered confidently
despite no supporting evidence in the corpus. Answer relevancy, precision and recall are `null`
for it — the behaviour, not a metric, is the result.

![Failure diff](reports/screenshots/06-failure-diff.png)

`analyze_failures` produces that diff mechanically: per-metric and per-query-type deltas, plus
newly failing and newly passing questions. Precision and recall are unchanged to four decimals in
iteration 2 — the control proving the intervention touched only the abstention decision.

### Step 9 — Gate it so the claims stay true

```bash
python -m scripts.gates
```

![All gates green](reports/screenshots/02-gates-11-11.png)

Eleven gates: lint, format, strict typing, tests with an 80% coverage floor, a **determinism gate**
that runs the pipeline twice at seed 42 and compares the output trees byte for byte, secret scan,
dependency audit, SAST, dangerous-call scan, hardcoded-key scan, and a check that the
prompt-injection guard is present. A gate that cannot run reports `SKIP` with a reason; it never
silently passes.

![Tests and coverage](reports/screenshots/03-tests-coverage.png)

---

## Results

426 documents → 1 846 recursive chunks → 40 golden questions over 28 documents.

| Segment | n | faithfulness | answer relevancy | context precision | context recall |
|---|---|---|---|---|---|
| overall | 40 | 1.0000 | 0.7804 | 0.9358 | 0.8589 |
| lookup | 16 | 1.0000 | 0.8238 | 0.8715 | 0.8339 |
| synthesis | 8 | 1.0000 | 0.7602 | 1.0000 | 0.8019 |
| exact term | 8 | 1.0000 | 0.7138 | 1.0000 | 0.9659 |
| unanswerable | 8 | – | – | – | – |

`abstention_accuracy` 0.125 · latency p50 11.35 ms, p95 14.26 ms · marginal cost $0.00

Recall falls as the number of required evidence spans rises (0.966 → 0.834 → 0.802) and precision
*inverts* (1.000 on hard segments, 0.872 on lookups). A single averaged score would have hidden
both, which is why every report is segmented.

| Ablation | context recall | exact term recall | answer relevancy | latency |
|---|---|---|---|---|
| rerank on | **0.8589** | **0.9659** | 0.7804 | – |
| rerank off | 0.7878 | 0.8400 | 0.7337 | −4.83 ms |

---

## Reproducing

```bash
python -m scripts.fetch_corpus            # pin + checksum
python -m scripts.fetch_corpus --verify   # offline integrity check
python -m scripts.golden_tool validate    # 40 questions, every anchor verified verbatim
python -m scripts.run_pipeline --seed 42 --out runs/baseline
python -m scripts.run_pipeline --seed 42 --out runs/rerank_off --label rerank_off --no-rerank
RAG_ABSTENTION_SCORE_FLOOR=0.56 python -m scripts.run_pipeline --seed 42 --out runs/iteration2 --label iteration2
python -m scripts.analyze_failures --baseline reports/baseline_metrics.json --iteration reports/iteration2_metrics.json
python -m obs.tradeoff --runs reports/rerank_off_metrics.json reports/baseline_metrics.json --out reports/cost_quality.json
python -m chunking.chunk_compare
python -m scripts.build_demo
python -m scripts.gates
pytest -q                                 # 259 tests, 90% coverage
```

To swap in real models: `RAG_LLM_PROVIDER=openai`, `RAG_EMBEDDING_PROVIDER=sentence_transformers`,
`RERANK_PROVIDER=bge` (the last two need `pip install -e ".[ml]"`). The determinism gate only
applies to the deterministic stack.

---

## Reading the numbers honestly

- **Faithfulness 1.0 is structural.** The reader is extractive; it can only emit context
  sentences. It measures retrieval, not generation quality.
- **The judge is coverage-based, not entailment.** These metrics are RAGAS-shaped, not
  RAGAS-comparable: context precision uses continuous weights rather than RAGAS's binarised ones.
- **The reranker is lexical.** Its `+0.126` exact-term gain is an identifier-matching effect, and
  it shares a tokenizer with BM25, so it is correlated with the sparse path — not independent
  evidence. Claims about neural cross-encoders need `RERANK_PROVIDER=bge`.
- **40 questions, 8 per segment.** Differences under ~0.03 are noise; the diff tool declares its
  epsilon explicitly rather than hiding it.
- **Answerability is unsolved, only tuned.** That is the honest conclusion of three iterations,
  and it is written up rather than threshold-shopped.

Full analysis: [`reports/failure_analysis.md`](reports/failure_analysis.md) ·
[`reports/iteration_log.md`](reports/iteration_log.md).

---

## Layout

```
src/common/     types with enforced invariants, anchor resolution, config, deterministic io
src/ingest/     corpus to Document, fence-aware markdown and AST-parsed Python
src/chunking/   fixed / recursive / semantic, plus the size sweep
src/retrieval/  dense, BM25, RRF, reranker, per-stage diagnose funnel
src/eval/       four metrics, segmentation, failure clusters, report writer
src/obs/        stage timers, cost from config/pricing.json, P50/P95, trade-off table
src/llm/        sanitisation, tokenizer, providers, extractive reader, judge
scripts/        fetch_corpus, run_pipeline, gates, analyze_failures, build_demo, golden_tool
data/golden/    the 40-question golden set
reports/        committed evaluation artefacts, screenshots and analysis
docs/           demo.html, index.html and .nojekyll (GitHub Pages)
```


## License

MIT. The corpus is the FastAPI documentation (MIT), pinned by commit and checksummed in
`data/raw/manifest.json`.
