# Evaluation report: baseline

| Field | Value |
|---|---|
| run_id | pipeline.42.8ccb8ade50 |
| schema_version | 1.0 |
| questions | 40 |
| chunking_strategy | recursive |
| embedding_provider | hashing |
| rerank_enabled | True |
| generated_at | 1970-01-01T00:00:00Z |

## Overall

| Metric | Overall | n |
|---|---|---|
| faithfulness | 1.0000 | 40 |
| answer_relevancy | 0.7804 | 40 |
| context_precision | 0.9358 | 40 |
| context_recall | 0.8589 | 40 |
| abstention_accuracy | 0.1250 | 8 |

Means are taken over questions where the metric is defined; `n` counts the questions that back the value (for `abstention_accuracy`, the unanswerable ones).

## By query type

| Query type | n | faithfulness | answer_relevancy | context_precision | context_recall | abstention_accuracy |
|---|---|---|---|---|---|---|
| lookup | 16 | 1.0000 | 0.8238 | 0.8715 | 0.8339 | n/a |
| synthesis | 8 | 1.0000 | 0.7602 | 1.0000 | 0.8019 | n/a |
| exact_term | 8 | 1.0000 | 0.7138 | 1.0000 | 0.9659 | n/a |
| unanswerable | 8 | 1.0000 | n/a | n/a | n/a | 0.1250 |

`abstention_accuracy` is defined only for segments containing unanswerable questions (it is n/a elsewhere). All four query types are listed even when empty.

## Worst queries

| qid | query type | worst metric | value | faithfulness | answer_relevancy | context_precision | context_recall | stage diagnosis | abstained |
|---|---|---|---|---|---|---|---|---|---|
| q009 | lookup | context_precision | 0.0000 | 1.0000 | 0.8000 | 0.0000 | 0.0000 | dense_miss | no |
| q012 | lookup | context_precision | 0.3333 | 1.0000 | 0.6000 | 0.3333 | 1.0000 | success | no |
| q025 | synthesis | context_recall | 0.3750 | 1.0000 | 0.7500 | 1.0000 | 0.3750 | reranker_filtered | no |
| q031 | synthesis | answer_relevancy | 0.4286 | 1.0000 | 0.4286 | 1.0000 | 0.7857 | reranker_filtered | no |
| q023 | exact_term | answer_relevancy | 0.5000 | 1.0000 | 0.5000 | 1.0000 | 0.7273 | success | no |
| q032 | synthesis | answer_relevancy | 0.5000 | 1.0000 | 0.5000 | 1.0000 | 0.9474 | success | no |
| q020 | exact_term | answer_relevancy | 0.5714 | 1.0000 | 0.5714 | 1.0000 | 1.0000 | success | no |
| q015 | lookup | answer_relevancy | 0.6000 | 1.0000 | 0.6000 | 1.0000 | 0.6667 | dense_miss | no |
| q010 | lookup | context_precision | 0.6111 | 1.0000 | 0.6667 | 0.6111 | 1.0000 | dense_miss | no |
| q016 | lookup | context_recall | 0.6250 | 1.0000 | 1.0000 | 1.0000 | 0.6250 | dense_miss | no |

Lowest-scoring queries only; up to 10 are shown.

## Failure clusters

| Cluster | Pattern | Cases |
|---|---|---|
| false_confidence | unfounded_confidence | 3 |
| reranker_filtered | reranker_dropped_evidence | 2 |

### false_confidence

Pattern: `unfounded_confidence`.

| qid | query type | worst metric | value | stage diagnosis |
|---|---|---|---|---|
| q034 | unanswerable | faithfulness | 1.0000 | not_applicable |
| q035 | unanswerable | faithfulness | 1.0000 | not_applicable |
| q036 | unanswerable | faithfulness | 1.0000 | not_applicable |

### reranker_filtered

Pattern: `reranker_dropped_evidence`.

| qid | query type | worst metric | value | stage diagnosis |
|---|---|---|---|---|
| q025 | synthesis | context_recall | 0.3750 | reranker_filtered |
| q031 | synthesis | answer_relevancy | 0.4286 | reranker_filtered |

Full per-case traces (diagnose blocks, retrieved ids, answer vs reference, `abstained`) are embedded in the JSON run under `failures`. For `false_confidence` and `unnecessary_abstention` the metric columns are the least-bad *defined* metric; the decisive signal is the abstention behaviour.
