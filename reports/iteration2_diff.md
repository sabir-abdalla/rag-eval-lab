# Failure diff: baseline -> iteration2

Failure threshold: worst metric < 0.5000. Noise epsilon: |delta| < 0.0100.
delta = iteration - baseline; all four metrics are higher-is-better.

## Overall

| Metric | Baseline | Iteration | Delta abs | Delta rel | Direction |
|---|---|---|---|---|---|
| faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| answer_relevancy | 0.7804 | 0.7200 | -0.0604 | -7.74% | regressed |
| context_precision | 0.9358 | 0.9358 | 0.0000 | 0.00% | unchanged |
| context_recall | 0.8589 | 0.8589 | 0.0000 | 0.00% | unchanged |

## By query type

| Query type | n (baseline) | n (iteration) | Metric | Baseline | Iteration | Delta abs | Delta rel | Direction |
|---|---|---|---|---|---|---|---|---|
| lookup | 16 | 16 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| lookup | 16 | 16 | answer_relevancy | 0.8238 | 0.7030 | -0.1208 | -14.67% | regressed |
| lookup | 16 | 16 | context_precision | 0.8715 | 0.8715 | 0.0000 | 0.00% | unchanged |
| lookup | 16 | 16 | context_recall | 0.8339 | 0.8339 | 0.0000 | 0.00% | unchanged |
| synthesis | 8 | 8 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| synthesis | 8 | 8 | answer_relevancy | 0.7602 | 0.7602 | 0.0000 | 0.00% | unchanged |
| synthesis | 8 | 8 | context_precision | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| synthesis | 8 | 8 | context_recall | 0.8019 | 0.8019 | 0.0000 | 0.00% | unchanged |
| exact_term | 8 | 8 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| exact_term | 8 | 8 | answer_relevancy | 0.7138 | 0.7138 | 0.0000 | 0.00% | unchanged |
| exact_term | 8 | 8 | context_precision | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| exact_term | 8 | 8 | context_recall | 0.9659 | 0.9659 | 0.0000 | 0.00% | unchanged |
| unanswerable | 8 | 8 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| unanswerable | 8 | 8 | answer_relevancy | n/a | n/a | n/a | n/a | unchanged |
| unanswerable | 8 | 8 | context_precision | n/a | n/a | n/a | n/a | unchanged |
| unanswerable | 8 | 8 | context_recall | n/a | n/a | n/a | n/a | unchanged |

## Queries that changed

| Qid | Query type | Status | Baseline worst | Iteration worst | Delta abs | Delta rel |
|---|---|---|---|---|---|---|
| q009 | lookup | still_failing | context_precision 0.0000 | context_precision 0.0000 | 0.0000 | n/a |
| q010 | lookup | newly_failing | context_precision 0.6111 | answer_relevancy 0.0000 | -0.6111 | -100.00% |
| q011 | lookup | newly_failing | answer_relevancy 0.6667 | answer_relevancy 0.0000 | -0.6667 | -100.00% |
| q012 | lookup | still_failing | context_precision 0.3333 | answer_relevancy 0.0000 | -0.3333 | -100.00% |
| q025 | synthesis | still_failing | context_recall 0.3750 | context_recall 0.3750 | 0.0000 | 0.00% |
| q031 | synthesis | still_failing | answer_relevancy 0.4286 | answer_relevancy 0.4286 | 0.0000 | 0.00% |
| q034 | unanswerable | changed | faithfulness 1.0000 | n/a | n/a | n/a |
| q035 | unanswerable | changed | faithfulness 1.0000 | n/a | n/a | n/a |
| q038 | unanswerable | changed | faithfulness 1.0000 | n/a | n/a | n/a |
| q039 | unanswerable | changed | faithfulness 1.0000 | n/a | n/a | n/a |
