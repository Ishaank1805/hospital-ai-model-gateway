# Selector downstream QA, fresh test set: 20261107T135532Z-d8e6811-full-wide

**VERDICTS GIVEN**

Rows: 1500 of 1500. Selector `wide`. Commit `d8e6811`. Reader `Qwen/Qwen2.5-3B-Instruct` at `aa8e7253`. Data SHA-256 `b93541923d98…`, 300 patients. Primary metric: squad_f1; paired bootstrap within task, 10,000 resamples.

## Pre-registered verdicts

| | Contrast | Δ SQuAD F1 | 95% CI | Verdict | Δ original F1 | Δ entity recall |
|---|---|---:|---|---|---:|---:|
| H1 | PubMedBERT selector − Full note (non-inferiority, margin 0.02) | -0.036 | -0.054 to -0.019 | **INCONCLUSIVE** | -0.024 | -0.036 |
| H2 | PubMedBERT selector − Random, matched (superiority) | +0.152 | +0.130 to +0.176 | **BETTER** | +0.124 | +0.127 |

## Conditions

| Condition | n | SQuAD F1 | Original F1 | Entity recall | ROUGE-L | Share of note sent | Context tokens | Placeholder | Hit 100-token cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full note | 300 | 0.616 | 0.541 | 0.613 | 0.556 | 1.00 | 404 | 0.000 | 0.117 |
| Section rule | 300 | 0.606 | 0.534 | 0.606 | 0.547 | 0.91 | 369 | 0.000 | 0.117 |
| PubMedBERT selector | 300 | 0.580 | 0.517 | 0.578 | 0.527 | 0.28 | 108 | 0.000 | 0.087 |
| Random, matched | 300 | 0.428 | 0.393 | 0.451 | 0.394 | 0.28 | 108 | 0.000 | 0.070 |
| Lead, matched | 300 | 0.386 | 0.357 | 0.403 | 0.354 | 0.28 | 106 | 0.000 | 0.053 |

## Other contrasts (descriptive)

| A − B | Δ SQuAD F1 | 95% CI | Δ original F1 | 95% CI | Δ entity recall | 95% CI |
|---|---:|---|---:|---|---:|---|
| PubMedBERT selector − Lead, matched | +0.195 | +0.172 to +0.217 | +0.160 | +0.141 to +0.179 | +0.175 | +0.151 to +0.199 |
| PubMedBERT selector − Section rule | -0.025 | -0.044 to -0.007 | -0.017 | -0.031 to -0.002 | -0.029 | -0.049 to -0.009 |
| Section rule − Full note | -0.011 | -0.021 to -0.001 | -0.007 | -0.016 to +0.001 | -0.007 | -0.019 to +0.005 |
| Random, matched − Full note | -0.188 | -0.211 to -0.166 | -0.147 | -0.166 to -0.129 | -0.163 | -0.185 to -0.140 |

## SQuAD F1 by task

| Task | Full note | Section rule | PubMedBERT selector | Random, matched | Lead, matched | H1 Δ (CI) | H2 Δ (CI) |
|---|---:|---:|---:|---:|---:|---|---|
| Question Answering | 0.589 | 0.585 | 0.562 | 0.445 | 0.375 | -0.027 (-0.051 to -0.004) | +0.117 (+0.086 to +0.148) |
| Relation Extraction | 0.582 | 0.576 | 0.554 | 0.417 | 0.374 | -0.028 (-0.061 to +0.004) | +0.137 (+0.094 to +0.180) |
| Temporal Information Extraction | 0.709 | 0.681 | 0.647 | 0.413 | 0.419 | -0.062 (-0.103 to -0.023) | +0.234 (+0.183 to +0.285) |

## Length matching

Per patient, matched context tokens minus the selector's. Near zero on average means H2 compares equal amounts of text.

| Condition | Mean difference | Mean absolute difference | Selector mean | Above target |
|---|---:|---:|---:|---:|
| Random, matched | -0.3 | 1.1 | 107.8 | 18.0% |
| Lead, matched | -1.6 | 7.7 | 107.8 | 43.0% |

## By patient-ID band (descriptive)

The selector was trained on patients with IDs up to 21,096; the bands show whether its effect holds further along the dataset.

| Band | n | H1 Δ SQuAD F1 (CI) | H2 Δ SQuAD F1 (CI) |
|---|---:|---|---|
| IDs 21,097 to 60,000 | 81 | -0.021 (-0.053 to +0.010) | +0.186 (+0.142 to +0.230) |
| IDs 60,001 to 110,000 | 101 | -0.046 (-0.075 to -0.017) | +0.133 (+0.093 to +0.174) |
| IDs above 110,000 | 118 | -0.038 (-0.067 to -0.008) | +0.146 (+0.111 to +0.183) |

## Repeatability

30 of 30 re-answered (patient, condition) pairs gave an identical answer.
