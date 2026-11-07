# Selector downstream QA, fresh test set: 20261107T135437Z-d8e6811-full-narrow

**VERDICTS GIVEN**

Rows: 1500 of 1500. Selector `narrow`. Commit `d8e6811`. Reader `Qwen/Qwen2.5-3B-Instruct` at `aa8e7253`. Data SHA-256 `b93541923d98…`, 300 patients. Primary metric: squad_f1; paired bootstrap within task, 10,000 resamples.

## Pre-registered verdicts

| | Contrast | Δ SQuAD F1 | 95% CI | Verdict | Δ original F1 | Δ entity recall |
|---|---|---:|---|---|---:|---:|
| H1 | PubMedBERT selector − Full note (non-inferiority, margin 0.02) | -0.031 | -0.049 to -0.013 | **INCONCLUSIVE** | -0.021 | -0.030 |
| H2 | PubMedBERT selector − Random, matched (superiority) | +0.159 | +0.137 to +0.182 | **BETTER** | +0.127 | +0.135 |

## Conditions

| Condition | n | SQuAD F1 | Original F1 | Entity recall | ROUGE-L | Share of note sent | Context tokens | Placeholder | Hit 100-token cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full note | 300 | 0.616 | 0.541 | 0.613 | 0.556 | 1.00 | 404 | 0.000 | 0.117 |
| Section rule | 300 | 0.606 | 0.534 | 0.606 | 0.547 | 0.91 | 369 | 0.000 | 0.117 |
| PubMedBERT selector | 300 | 0.585 | 0.520 | 0.583 | 0.525 | 0.27 | 105 | 0.000 | 0.103 |
| Random, matched | 300 | 0.426 | 0.393 | 0.448 | 0.393 | 0.27 | 105 | 0.000 | 0.067 |
| Lead, matched | 300 | 0.381 | 0.355 | 0.402 | 0.352 | 0.27 | 104 | 0.000 | 0.050 |

## Other contrasts (descriptive)

| A − B | Δ SQuAD F1 | 95% CI | Δ original F1 | 95% CI | Δ entity recall | 95% CI |
|---|---:|---|---:|---|---:|---|
| PubMedBERT selector − Lead, matched | +0.204 | +0.182 to +0.227 | +0.165 | +0.146 to +0.184 | +0.181 | +0.158 to +0.204 |
| PubMedBERT selector − Section rule | -0.020 | -0.038 to -0.002 | -0.014 | -0.028 to +0.001 | -0.024 | -0.044 to -0.003 |
| Section rule − Full note | -0.011 | -0.021 to -0.001 | -0.007 | -0.016 to +0.001 | -0.007 | -0.019 to +0.005 |
| Random, matched − Full note | -0.190 | -0.213 to -0.167 | -0.147 | -0.166 to -0.129 | -0.165 | -0.188 to -0.142 |

## SQuAD F1 by task

| Task | Full note | Section rule | PubMedBERT selector | Random, matched | Lead, matched | H1 Δ (CI) | H2 Δ (CI) |
|---|---:|---:|---:|---:|---:|---|---|
| Question Answering | 0.589 | 0.585 | 0.560 | 0.443 | 0.375 | -0.028 (-0.054 to -0.003) | +0.118 (+0.086 to +0.149) |
| Relation Extraction | 0.582 | 0.576 | 0.567 | 0.416 | 0.373 | -0.016 (-0.046 to +0.014) | +0.151 (+0.111 to +0.191) |
| Temporal Information Extraction | 0.709 | 0.681 | 0.653 | 0.411 | 0.403 | -0.056 (-0.097 to -0.016) | +0.242 (+0.192 to +0.291) |

## Length matching

Per patient, matched context tokens minus the selector's. Near zero on average means H2 compares equal amounts of text.

| Condition | Mean difference | Mean absolute difference | Selector mean | Above target |
|---|---:|---:|---:|---:|
| Random, matched | -0.4 | 1.2 | 105.0 | 22.3% |
| Lead, matched | -1.0 | 7.5 | 105.0 | 47.7% |

## By patient-ID band (descriptive)

The selector was trained on patients with IDs up to 21,096; the bands show whether its effect holds further along the dataset.

| Band | n | H1 Δ SQuAD F1 (CI) | H2 Δ SQuAD F1 (CI) |
|---|---:|---|---|
| IDs 21,097 to 60,000 | 81 | -0.026 (-0.059 to +0.007) | +0.177 (+0.135 to +0.219) |
| IDs 60,001 to 110,000 | 101 | -0.025 (-0.054 to +0.003) | +0.158 (+0.122 to +0.194) |
| IDs above 110,000 | 118 | -0.039 (-0.069 to -0.008) | +0.148 (+0.111 to +0.186) |

## Repeatability

30 of 30 re-answered (patient, condition) pairs gave an identical answer.
