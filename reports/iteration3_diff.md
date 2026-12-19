# Failure diff: iteration2 -> iteration3

Failure threshold: worst metric < 0.5000. Noise epsilon: |delta| < 0.0100.
delta = iteration - baseline; all four metrics are higher-is-better.

## Overall

| Metric | Baseline | Iteration | Delta abs | Delta rel | Direction |
|---|---|---|---|---|---|
| faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| answer_relevancy | 0.7200 | 0.5049 | -0.2151 | -29.87% | regressed |
| context_precision | 0.9358 | 0.9358 | 0.0000 | 0.00% | unchanged |
| context_recall | 0.8589 | 0.8589 | 0.0000 | 0.00% | unchanged |

## By query type

| Query type | n (baseline) | n (iteration) | Metric | Baseline | Iteration | Delta abs | Delta rel | Direction |
|---|---|---|---|---|---|---|---|---|
| lookup | 16 | 16 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| lookup | 16 | 16 | answer_relevancy | 0.7030 | 0.4400 | -0.2629 | -37.40% | regressed |
| lookup | 16 | 16 | context_precision | 0.8715 | 0.8715 | 0.0000 | 0.00% | unchanged |
| lookup | 16 | 16 | context_recall | 0.8339 | 0.8339 | 0.0000 | 0.00% | unchanged |
| synthesis | 8 | 8 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| synthesis | 8 | 8 | answer_relevancy | 0.7602 | 0.6664 | -0.0938 | -12.33% | regressed |
| synthesis | 8 | 8 | context_precision | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| synthesis | 8 | 8 | context_recall | 0.8019 | 0.8019 | 0.0000 | 0.00% | unchanged |
| exact_term | 8 | 8 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| exact_term | 8 | 8 | answer_relevancy | 0.7138 | 0.4732 | -0.2406 | -33.71% | regressed |
| exact_term | 8 | 8 | context_precision | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| exact_term | 8 | 8 | context_recall | 0.9659 | 0.9659 | 0.0000 | 0.00% | unchanged |
| unanswerable | 8 | 8 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| unanswerable | 8 | 8 | answer_relevancy | n/a | n/a | n/a | n/a | unchanged |
| unanswerable | 8 | 8 | context_precision | n/a | n/a | n/a | n/a | unchanged |
| unanswerable | 8 | 8 | context_recall | n/a | n/a | n/a | n/a | unchanged |

## Queries that changed

| Qid | Query type | Status | Baseline worst | Iteration worst | Delta abs | Delta rel |
|---|---|---|---|---|---|---|
| q002 | lookup | newly_failing | answer_relevancy 0.8571 | answer_relevancy 0.0000 | -0.8571 | -100.00% |
| q003 | lookup | newly_failing | context_recall 0.8750 | answer_relevancy 0.0000 | -0.8750 | -100.00% |
| q004 | lookup | newly_failing | answer_relevancy 0.7500 | answer_relevancy 0.0000 | -0.7500 | -100.00% |
| q008 | lookup | newly_failing | answer_relevancy 0.8000 | answer_relevancy 0.0000 | -0.8000 | -100.00% |
| q009 | lookup | still_failing | context_precision 0.0000 | answer_relevancy 0.0000 | 0.0000 | n/a |
| q010 | lookup | still_failing | answer_relevancy 0.0000 | answer_relevancy 0.0000 | 0.0000 | n/a |
| q011 | lookup | still_failing | answer_relevancy 0.0000 | answer_relevancy 0.0000 | 0.0000 | n/a |
| q012 | lookup | still_failing | answer_relevancy 0.0000 | answer_relevancy 0.0000 | 0.0000 | n/a |
| q021 | exact_term | newly_failing | answer_relevancy 0.6250 | answer_relevancy 0.0000 | -0.6250 | -100.00% |
| q023 | exact_term | newly_failing | answer_relevancy 0.5000 | answer_relevancy 0.0000 | -0.5000 | -100.00% |
| q024 | exact_term | newly_failing | answer_relevancy 0.8000 | answer_relevancy 0.0000 | -0.8000 | -100.00% |
| q025 | synthesis | still_failing | context_recall 0.3750 | answer_relevancy 0.0000 | -0.3750 | -100.00% |
| q031 | synthesis | still_failing | answer_relevancy 0.4286 | answer_relevancy 0.4286 | 0.0000 | 0.00% |
| q037 | unanswerable | changed | faithfulness 1.0000 | n/a | n/a | n/a |
| q040 | unanswerable | changed | faithfulness 1.0000 | n/a | n/a | n/a |
