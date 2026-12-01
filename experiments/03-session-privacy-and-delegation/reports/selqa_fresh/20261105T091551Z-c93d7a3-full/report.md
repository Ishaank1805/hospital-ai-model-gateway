# Selector downstream QA, fresh test set: 20261105T091551Z-c93d7a3-full

**VERDICTS GIVEN**

Rows: 1500 of 1500. Commit `c93d7a3`. Reader `Qwen/Qwen2.5-3B-Instruct` at `aa8e7253`. Data SHA-256 `b93541923d98…`, 300 patients. Primary metric: squad_f1; paired bootstrap within task, 10,000 resamples.

## Pre-registered verdicts

| | Contrast | Δ SQuAD F1 | 95% CI | Verdict | Δ original F1 | Δ entity recall |
|---|---|---:|---|---|---:|---:|
| H1 | PubMedBERT selector − Full note (non-inferiority, margin 0.02) | -0.030 | -0.048 to -0.011 | **INCONCLUSIVE** | -0.017 | -0.025 |
| H2 | PubMedBERT selector − Random, matched (superiority) | +0.156 | +0.134 to +0.178 | **BETTER** | +0.127 | +0.132 |

## Conditions

| Condition | n | SQuAD F1 | Original F1 | Entity recall | ROUGE-L | Share of note sent | Context tokens | Placeholder | Hit 100-token cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full note | 300 | 0.616 | 0.541 | 0.613 | 0.556 | 1.00 | 404 | 0.000 | 0.117 |
| Section rule | 300 | 0.606 | 0.534 | 0.606 | 0.547 | 0.91 | 369 | 0.000 | 0.117 |
| PubMedBERT selector | 300 | 0.587 | 0.524 | 0.588 | 0.524 | 0.29 | 113 | 0.000 | 0.093 |
| Random, matched | 300 | 0.431 | 0.396 | 0.456 | 0.395 | 0.29 | 112 | 0.000 | 0.070 |
| Lead, matched | 300 | 0.391 | 0.363 | 0.411 | 0.360 | 0.29 | 111 | 0.000 | 0.057 |

## Other contrasts (descriptive)

| A − B | Δ SQuAD F1 | 95% CI | Δ original F1 | 95% CI | Δ entity recall | 95% CI |
|---|---:|---|---:|---|---:|---|
| PubMedBERT selector − Lead, matched | +0.196 | +0.174 to +0.218 | +0.161 | +0.142 to +0.179 | +0.177 | +0.154 to +0.201 |
| PubMedBERT selector − Section rule | -0.019 | -0.038 to -0.001 | -0.010 | -0.025 to +0.005 | -0.018 | -0.039 to +0.002 |
| Section rule − Full note | -0.011 | -0.021 to -0.001 | -0.007 | -0.016 to +0.001 | -0.007 | -0.019 to +0.005 |
| Random, matched − Full note | -0.185 | -0.209 to -0.163 | -0.144 | -0.164 to -0.126 | -0.157 | -0.180 to -0.134 |

## SQuAD F1 by task

| Task | Full note | Section rule | PubMedBERT selector | Random, matched | Lead, matched | H1 Δ (CI) | H2 Δ (CI) |
|---|---:|---:|---:|---:|---:|---|---|
| Question Answering | 0.589 | 0.585 | 0.570 | 0.448 | 0.387 | -0.019 (-0.042 to +0.004) | +0.122 (+0.092 to +0.152) |
| Relation Extraction | 0.582 | 0.576 | 0.561 | 0.414 | 0.380 | -0.022 (-0.054 to +0.011) | +0.147 (+0.107 to +0.186) |
| Temporal Information Extraction | 0.709 | 0.681 | 0.650 | 0.424 | 0.414 | -0.059 (-0.105 to -0.016) | +0.226 (+0.173 to +0.276) |

## Length matching

Per patient, matched context tokens minus the selector's. Near zero on average means H2 compares equal amounts of text.

| Condition | Mean difference | Mean absolute difference | Selector mean | Above target |
|---|---:|---:|---:|---:|
| Random, matched | -0.3 | 1.2 | 112.7 | 20.7% |
| Lead, matched | -1.3 | 7.8 | 112.7 | 42.3% |

## By patient-ID band (descriptive)

The selector was trained on patients with IDs up to 21,096; the bands show whether its effect holds further along the dataset.

| Band | n | H1 Δ SQuAD F1 (CI) | H2 Δ SQuAD F1 (CI) |
|---|---:|---|---|
| IDs 21,097 to 60,000 | 81 | -0.015 (-0.046 to +0.015) | +0.186 (+0.146 to +0.226) |
| IDs 60,001 to 110,000 | 101 | -0.040 (-0.072 to -0.008) | +0.132 (+0.094 to +0.171) |
| IDs above 110,000 | 118 | -0.031 (-0.062 to +0.000) | +0.155 (+0.120 to +0.190) |

## Repeatability

30 of 30 re-answered (patient, condition) pairs gave an identical answer.
