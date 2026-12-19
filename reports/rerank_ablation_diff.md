# Failure diff: baseline -> rerank_off

Failure threshold: worst metric < 0.5000. Noise epsilon: |delta| < 0.0100.
delta = iteration - baseline; all four metrics are higher-is-better.

## Overall

| Metric | Baseline | Iteration | Delta abs | Delta rel | Direction |
|---|---|---|---|---|---|
| faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| answer_relevancy | 0.7804 | 0.7337 | -0.0467 | -5.99% | regressed |
| context_precision | 0.9358 | 0.9392 | +0.0035 | +0.37% | improved |
| context_recall | 0.8589 | 0.7878 | -0.0711 | -8.28% | regressed |

## By query type

| Query type | n (baseline) | n (iteration) | Metric | Baseline | Iteration | Delta abs | Delta rel | Direction |
|---|---|---|---|---|---|---|---|---|
| lookup | 16 | 16 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| lookup | 16 | 16 | answer_relevancy | 0.8238 | 0.7373 | -0.0865 | -10.50% | regressed |
| lookup | 16 | 16 | context_precision | 0.8715 | 0.9193 | +0.0477 | +5.48% | improved |
| lookup | 16 | 16 | context_recall | 0.8339 | 0.7682 | -0.0657 | -7.88% | regressed |
| synthesis | 8 | 8 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| synthesis | 8 | 8 | answer_relevancy | 0.7602 | 0.7512 | -0.0089 | -1.17% | regressed |
| synthesis | 8 | 8 | context_precision | 1.0000 | 0.9392 | -0.0608 | -6.08% | regressed |
| synthesis | 8 | 8 | context_recall | 0.8019 | 0.7748 | -0.0271 | -3.38% | regressed |
| exact_term | 8 | 8 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| exact_term | 8 | 8 | answer_relevancy | 0.7138 | 0.7089 | -0.0049 | -0.69% | regressed |
| exact_term | 8 | 8 | context_precision | 1.0000 | 0.9792 | -0.0208 | -2.08% | regressed |
| exact_term | 8 | 8 | context_recall | 0.9659 | 0.8400 | -0.1259 | -13.04% | regressed |
| unanswerable | 8 | 8 | faithfulness | 1.0000 | 1.0000 | 0.0000 | 0.00% | unchanged |
| unanswerable | 8 | 8 | answer_relevancy | n/a | n/a | n/a | n/a | unchanged |
| unanswerable | 8 | 8 | context_precision | n/a | n/a | n/a | n/a | unchanged |
| unanswerable | 8 | 8 | context_recall | n/a | n/a | n/a | n/a | unchanged |

## Queries that changed

| Qid | Query type | Status | Baseline worst | Iteration worst | Delta abs | Delta rel |
|---|---|---|---|---|---|---|
| q001 | lookup | changed | context_recall 0.7500 | context_recall 0.5000 | -0.2500 | -33.33% |
| q002 | lookup | changed | answer_relevancy 0.8571 | answer_relevancy 0.7143 | -0.1429 | -16.67% |
| q003 | lookup | changed | context_recall 0.8750 | context_recall 0.5000 | -0.3750 | -42.86% |
| q005 | lookup | changed | context_recall 0.7500 | context_recall 0.6250 | -0.1250 | -16.67% |
| q006 | lookup | changed | faithfulness 1.0000 | answer_relevancy 0.6667 | -0.3333 | -33.33% |
| q009 | lookup | newly_passing | context_precision 0.0000 | faithfulness 1.0000 | +1.0000 | n/a |
| q010 | lookup | changed | context_precision 0.6111 | context_recall 0.5000 | -0.1111 | -18.18% |
| q011 | lookup | newly_failing | answer_relevancy 0.6667 | answer_relevancy 0.3333 | -0.3333 | -50.00% |
| q012 | lookup | still_failing | context_precision 0.3333 | answer_relevancy 0.4000 | +0.0667 | +20.00% |
| q013 | lookup | changed | context_recall 0.8000 | context_recall 0.6000 | -0.2000 | -25.00% |
| q014 | lookup | newly_failing | answer_relevancy 0.7500 | answer_relevancy 0.3750 | -0.3750 | -50.00% |
| q016 | lookup | changed | context_recall 0.6250 | context_recall 0.5000 | -0.1250 | -20.00% |
| q018 | exact_term | newly_failing | answer_relevancy 0.7500 | context_recall 0.3333 | -0.4167 | -55.56% |
| q020 | exact_term | changed | answer_relevancy 0.5714 | answer_relevancy 0.8571 | +0.2857 | +50.00% |
| q021 | exact_term | changed | answer_relevancy 0.6250 | answer_relevancy 0.5000 | -0.1250 | -20.00% |
| q024 | exact_term | changed | answer_relevancy 0.8000 | answer_relevancy 0.6000 | -0.2000 | -25.00% |
| q025 | synthesis | still_failing | context_recall 0.3750 | context_recall 0.3750 | 0.0000 | 0.00% |
| q026 | synthesis | changed | answer_relevancy 0.7500 | answer_relevancy 0.5000 | -0.2500 | -33.33% |
| q027 | synthesis | changed | context_recall 0.9091 | context_recall 0.7273 | -0.1818 | -20.00% |
| q028 | synthesis | changed | context_recall 0.9412 | context_recall 0.8824 | -0.0588 | -6.25% |
| q029 | synthesis | changed | context_recall 0.8000 | answer_relevancy 0.6250 | -0.1750 | -21.88% |
| q031 | synthesis | newly_passing | answer_relevancy 0.4286 | answer_relevancy 0.8571 | +0.4286 | +100.00% |
| q033 | unanswerable | changed | n/a | faithfulness 1.0000 | n/a | n/a |
| q034 | unanswerable | changed | faithfulness 1.0000 | n/a | n/a | n/a |
