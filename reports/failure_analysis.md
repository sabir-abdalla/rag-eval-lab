# Failure Analysis

**Run:** `pipeline.42.8ccb8ade50` — recursive chunking, hashing embeddings, lexical reranker,
extractive reader. 426 documents → 1 846 chunks, 40 golden questions, 0 coverage gaps.
**Artefacts:** [`baseline_metrics.json`](baseline_metrics.json) ·
[`eval_report.md`](eval_report.md) · [`iteration2_diff.md`](iteration2_diff.md) ·
[`rerank_ablation_diff.md`](rerank_ablation_diff.md) · [`cost_quality.json`](cost_quality.json) ·
[`chunk_comparison.json`](chunk_comparison.json)

> **Read this first.** The shipped stack is entirely offline: a feature-hashing embedder, a
> lexical reranker and an **extractive** reader. Faithfulness is therefore 1.000 by
> construction — every answer sentence is lifted from the retrieved context. That is not a
> triumph; it is a controlled condition. It means any faithfulness or recall movement in this
> report is attributable to *retrieval and context assembly*, with generation ruled out as a
> confound. Numbers are **not** comparable to published RAGAS results with an LLM judge.

## Baseline

| Segment | n | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|---|
| overall | 40 | 1.0000 | 0.7804 | 0.9358 | 0.8589 |
| lookup | 16 | 1.0000 | 0.8238 | 0.8715 | 0.8339 |
| synthesis | 8 | 1.0000 | 0.7602 | 1.0000 | 0.8019 |
| exact_term | 8 | 1.0000 | 0.7138 | 1.0000 | 0.9659 |
| unanswerable | 8 | 1.0000 | n/a | n/a | n/a |

`abstention_accuracy = 0.125` (1 of 8 unanswerable questions correctly refused).
Latency p50 **11.35 ms**, p95 **14.26 ms**, bottleneck **retrieve** (79 % of time).
Marginal cost **$0.00** — every component is local.

The aggregate hides the story, which is why segmentation is mandatory:

- **`context_recall` differences are the signal.** exact_term 0.966 vs lookup 0.834 vs
  synthesis 0.802. Recall degrades exactly as the number of required evidence spans grows —
  not uniformly across the board.
- **`context_precision` is 1.000 on synthesis and exact_term** but 0.872 on lookup. The
  system finds the right neighbourhood and then wastes slots on near-duplicates for simple
  questions, while for hard questions it is unusually clean. That inverted pattern is a
  retrieval-order artefact, not a quality win.

---

## Pattern 1 — Unfounded confidence on unanswerable questions

**Severity: highest.** This is the failure that would actually hurt a user, because the system
answers instead of refusing.

**Symptom.** Baseline `abstention_accuracy = 0.125`. Seven of eight unanswerable questions
("How do I configure Redis sessions?", "Which pgvector index?", "What is the default
`TestClient` timeout?") were answered with confident, extractive, cited text. Failure cluster
`false_confidence`, pattern `unfounded_confidence`.

**Diagnosis.** Not a retrieval bug and not a generation bug — an *answerability* bug. The
reader refuses only when the retrieved context covers < 34 % of the query's content tokens.
Unanswerable questions about this domain share most of their vocabulary with the corpus
("FastAPI", "configure", "support", "application"), so coverage stays high while the
*distinctive* term ("redis", "pgvector", "timeout") is absent. Measured directly across the 40
questions: unanswerable top-1 rerank score mean **0.541** vs 0.681/0.715/0.725 for
lookup/exact_term/synthesis — a real separation of means with **overlapping ranges**
(q036, "HTTP/3", scores 0.698 and covers 100 % of its query terms because "HTTP" and "3"
tokenise separately and both exist in the corpus).

**Intervention (iteration 2).** `RAG_ABSTENTION_SCORE_FLOOR=0.56` — abstain when the best
reranked context scores below the floor. One knob, one hypothesis, config-only.

**Result.** `abstention_accuracy 0.125 → 0.625` (1/8 → 5/8). Cost: three answerable queries
(q010, q011, q012) are now wrongly refused, and `answer_relevancy` falls 0.7804 → 0.7200
(−7.7 %), all of it in the lookup segment (−0.121). `context_precision`, `context_recall` and
`faithfulness` are **unchanged to four decimals** — retrieval was untouched, which is the
control that proves the intervention did only what it claimed. Verdict:
**partially effective**. See [`iteration_log.md`](iteration_log.md) §Iteration 2.

**Residual risk.** The floor trades one failure mode for another; it does not solve the
problem. q036, q037 and q040 remain falsely confident, and any threshold that catches them
starts refusing answerable lookups. **Lexical signals cannot separate "not in the corpus" from
"phrased differently from the corpus."** Breaking that requires an entailment-capable judge or
reader (`RAG_LLM_PROVIDER=openai|ollama`); the deterministic stack can only tune the operating
point, and this report says so rather than picking the threshold that flatters the table.

---

## Pattern 2 — The reranker discards evidence that fusion had already retrieved

**Symptom.** Cluster `reranker_filtered`, 2 cases (q025, q031). Both synthesis. For q025 the
funnel shows `stage_hit = {dense: false, sparse: true, fused: true, reranked: false}` — the
evidence was present in the fused top-10 and did not survive the top-3 rerank cut.
`context_recall` 0.375.

**Diagnosis.** `top_k_rerank=3` applied to a synthesis question requiring four evidence spans.
This is a *budget* failure disguised as a ranking failure: the reranker is not scoring the
evidence low, the list is simply too short. The distinction matters — the `failure_reason`
table was reordered during this project precisely so that stage attribution is unambiguous
(§5.1), and this is the case that motivated it.

**Intervention.** None at this top-k. Isolated instead by the rerank ablation
([`rerank_ablation_diff.md`](rerank_ablation_diff.md)): turning reranking **off** costs
`context_recall` −0.071 overall and −0.126 on exact_term, but *improves* synthesis
`context_precision` 1.000 → 0.939 → i.e. the reranker is simultaneously recovering exact
identifiers and truncating multi-span answers. [`cost_quality.json`](cost_quality.json) calls
reranking `worth_it`: **+0.071 recall for +4.83 ms** and $0 marginal cost.

**Residual risk.** A single `top_k_rerank` serves all four question types, and the two effects
pull in opposite directions. The correct fix — per-query-type top-k, or a reranker told how many
evidence spans the question needs — needs an answerable "how many spans?" signal that this
system does not have. Unresolved by design, listed below.

---

## Pattern 3 — The dense path misses what BM25 and a joint lexical stage rescue

**Symptom.** `dense_miss` is the single most common stage diagnosis in the baseline (q009,
q010, q015, q016 among the worst ten). q009 is the hardest: `context_precision` 0.0 and
`context_recall` 0.0 while the answer is a bare `StaticFiles` class name.

**Diagnosis.** The hashing embedder is a bag of stemmed unigrams plus character trigrams: it
has no notion that `HTTPBearer` and "bearer token" are related, and no notion that `HTTP/3` is
one term rather than two. Exact identifiers fragment. This is a *deliberate* weakness — a weak
but honest dense retriever is the condition under which the hybrid argument can be tested at
all — and it is exactly the failure that BM25 exists to cover.

**Result (quantified, not asserted).** The ablation isolates the lexical stage's contribution:
`context_recall` on exact_term is **0.966 with reranking vs 0.840 without** (+0.126), and
lookup +0.066. The lexical second stage recovers identifier evidence that rank-only RRF buried.
Attribution: this is a *lexical* effect, not evidence that a neural cross-encoder would help —
`LexicalCrossEncoderReranker` shares `content_tokens` with BM25, so its signal is correlated
with the sparse path rather than independent evidence. Any claim about neural rerankers
requires `RERANK_PROVIDER=bge`.

**Residual risk.** q009 style failures (dense miss + sparse hit + fusion drops it) survive.
`failed_reason = fusion_lost` was never observed in the baseline — the interesting degradation
is `dense_miss`, and it is invisible in the aggregate `context_recall` of 0.859.

---

## Boundary: chunking strategy is not a differentiator at 512 tokens

Reported because a null result is a result, and because manufacturing a difference here would
have been easy ([`chunk_comparison.json`](chunk_comparison.json)):

| Strategy | chunks | mean tok | anchors covered in ≥1 chunk | split across boundary | lost |
|---|---|---|---|---|---|
| fixed | 1 592 | 429.9 | 100 % | 0 % | 0 % |
| recursive | 1 846 | 355.3 | 100 % | 0 % | 0 % |
| semantic | 4 312 | 145.2 | 92.7 % | 7.3 % | 0 % |

At 512 tokens a 20–400-character evidence anchor almost always fits inside one chunk, so fixed
and recursive are **indistinguishable**. Divergence appears only in the 128-token sweep, where
`fixed` truncates 2.4 % of anchors, `recursive` none, and `semantic` 4.9 %. The semantic
chunker's 0-overlap breakpoints are the only mechanism that genuinely splits evidence, and it
over-splits code (36 % of its chunks are under 64 tokens; 995 Python chunks averaging 59 tokens
vs 291 at 206 for fixed).

The honest statement: **on this corpus, at the configured size, chunking is not where quality
is lost — reranking and answerability are.** The golden set would need anchors spanning ~2 000
characters to separate the strategies at 512.

---

## Known unresolved issues

1. **Answerability is unsolved, only tuned.** Best operating point found: 5/8 refusals at the
   cost of 3/32 answerable questions. The root cause (lexical overlap between out-of-corpus
   questions and in-corpus vocabulary) is structural.
2. **One `top_k_rerank` for all question types** — the truncation/budget conflict in Pattern 2.
3. **`context_precision` uses continuous usefulness weights**, not RAGAS's binarised ones, so
   precision values are internally consistent but not comparable to RAGAS defaults.
4. **The judge is a heuristic**, not entailment. `faithfulness` cannot detect a confident wrong
   answer that copies context, and `answer_relevancy` penalises correct paraphrase.
5. **Small-n suppression.** Clusters with fewer than 2 cases are not emitted, which can hide a
   real single-occurrence mechanism (the baseline's `reranker_filtered` has exactly 2, one
   iteration away from disappearing from the report).
6. **Cost is $0.00 by construction**, so the cost/quality table currently exercises latency
   trade-offs only. The priced path is implemented and unit-tested with hosted rates
   (`gpt-4o-mini`, `text-embedding-3-small`, `cohere-rerank-3.5`) but has never run against a
   real provider.
7. **No statistical significance.** 40 questions; per-type means rest on 8 samples. Differences
   under ~0.03 should be treated as noise, which is why the diff tool declares an epsilon
   explicitly.
