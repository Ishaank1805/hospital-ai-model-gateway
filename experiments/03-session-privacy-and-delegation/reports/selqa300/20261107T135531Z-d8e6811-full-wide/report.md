# Selector downstream QA, original test set: 20261107T135531Z-d8e6811-full-wide

**VERDICTS GIVEN**

Rows: 1500 of 1500. Selector `wide`. Commit `d8e6811`. Reader `Qwen/Qwen2.5-3B-Instruct` at `aa8e7253`. Data SHA-256 `96840ce02c13…`, 300 patients. Primary metric: squad_f1; paired bootstrap within task, 10,000 resamples.

## Pre-registered verdicts

| | Contrast | Δ SQuAD F1 | 95% CI | Verdict | Δ original F1 | Δ entity recall |
|---|---|---:|---|---|---:|---:|
| H1 | PubMedBERT selector − Full note (non-inferiority, margin 0.02) | -0.025 | -0.041 to -0.008 | **INCONCLUSIVE** | -0.018 | -0.017 |
| H2 | PubMedBERT selector − Random, matched (superiority) | +0.150 | +0.127 to +0.174 | **BETTER** | +0.125 | +0.133 |

## Conditions

| Condition | n | SQuAD F1 | Original F1 | Entity recall | ROUGE-L | Share of note sent | Context tokens | Placeholder | Hit 100-token cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full note | 300 | 0.595 | 0.529 | 0.596 | 0.534 | 1.00 | 431 | 0.000 | 0.087 |
| Section rule | 300 | 0.586 | 0.521 | 0.586 | 0.523 | 0.89 | 385 | 0.000 | 0.103 |
| PubMedBERT selector | 300 | 0.571 | 0.510 | 0.579 | 0.514 | 0.28 | 112 | 0.000 | 0.113 |
| Random, matched | 300 | 0.421 | 0.385 | 0.446 | 0.379 | 0.27 | 111 | 0.000 | 0.070 |
| Lead, matched | 300 | 0.390 | 0.365 | 0.418 | 0.356 | 0.28 | 112 | 0.000 | 0.070 |

## Other contrasts (descriptive)

| A − B | Δ SQuAD F1 | 95% CI | Δ original F1 | 95% CI | Δ entity recall | 95% CI |
|---|---:|---|---:|---|---:|---|
| PubMedBERT selector − Lead, matched | +0.181 | +0.156 to +0.204 | +0.145 | +0.124 to +0.165 | +0.161 | +0.137 to +0.185 |
| PubMedBERT selector − Section rule | -0.015 | -0.033 to +0.002 | -0.010 | -0.025 to +0.004 | -0.007 | -0.026 to +0.012 |
| Section rule − Full note | -0.009 | -0.021 to +0.002 | -0.008 | -0.018 to +0.001 | -0.010 | -0.022 to +0.002 |
| Random, matched − Full note | -0.175 | -0.199 to -0.151 | -0.144 | -0.164 to -0.123 | -0.150 | -0.175 to -0.125 |

## SQuAD F1 by task

| Task | Full note | Section rule | PubMedBERT selector | Random, matched | Lead, matched | H1 Δ (CI) | H2 Δ (CI) |
|---|---:|---:|---:|---:|---:|---|---|
| Question Answering | 0.569 | 0.556 | 0.547 | 0.414 | 0.364 | -0.022 (-0.048 to +0.004) | +0.133 (+0.098 to +0.166) |
| Relation Extraction | 0.565 | 0.561 | 0.546 | 0.435 | 0.415 | -0.019 (-0.045 to +0.008) | +0.111 (+0.073 to +0.151) |
| Temporal Information Extraction | 0.682 | 0.672 | 0.645 | 0.412 | 0.404 | -0.037 (-0.072 to -0.001) | +0.233 (+0.179 to +0.289) |

## Length matching

Per patient, matched context tokens minus the selector's. Near zero on average means H2 compares equal amounts of text.

| Condition | Mean difference | Mean absolute difference | Selector mean | Above target |
|---|---:|---:|---:|---:|
| Random, matched | -0.5 | 1.3 | 111.9 | 17.0% |
| Lead, matched | +0.0 | 7.5 | 111.9 | 48.3% |

## By patient-ID band (descriptive)

The selector was trained on patients with IDs up to 21,096; the bands show whether its effect holds further along the dataset.

| Band | n | H1 Δ SQuAD F1 (CI) | H2 Δ SQuAD F1 (CI) |
|---|---:|---|---|
| IDs up to 21,096 (training range) | 300 | -0.025 (-0.041 to -0.008) | +0.150 (+0.127 to +0.174) |

## Reproduction check: first 100 patients against ishaan@fb933ed

Same prompt, reader and selector code as the original run, original metric. Descriptive only.

| Condition | n | Original F1 now | Archived | Entity recall % now | Archived | Token reduction % now | Archived |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full note | 100 | 0.5375 | 0.5375 | 59.50 | 59.50 | 0.00 | 0.00 |
| Section rule | 100 | 0.5336 | 0.5336 | 58.93 | 58.93 | 7.93 | 7.93 |
| PubMedBERT selector | 100 | 0.5385 | 0.5478 | 61.09 | 63.37 | 70.03 | 68.57 |

## Repeatability

30 of 30 re-answered (patient, condition) pairs gave an identical answer.
