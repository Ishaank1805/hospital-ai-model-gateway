# Selector downstream QA, all test patients: 20261104T213035Z-686b089-full

**VERDICTS GIVEN**

Rows: 2100 of 2100. Commit `686b089`. Reader `Qwen/Qwen2.5-3B-Instruct` at `aa8e7253`. Data SHA-256 `96840ce02c13…`, 300 patients. Primary metric: squad_f1; paired bootstrap within task, 10,000 resamples.

## Pre-registered verdicts

| | Contrast | Δ SQuAD F1 | 95% CI | Verdict | Δ original F1 | Δ entity recall |
|---|---|---:|---|---|---:|---:|
| H1 | PubMedBERT selector − Full note (non-inferiority, margin 0.02) | -0.003 | -0.019 to +0.013 | **NON-INFERIOR** | -0.004 | +0.005 |
| H2 | PubMedBERT selector − Random, matched (superiority) | +0.165 | +0.143 to +0.188 | **BETTER** | +0.134 | +0.146 |

## Conditions

| Condition | n | SQuAD F1 | Original F1 | Entity recall | ROUGE-L | Share of note sent | Context tokens | Placeholder | Hit 100-token cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full note | 300 | 0.596 | 0.529 | 0.597 | 0.534 | 1.00 | 431 | 0.000 | 0.087 |
| Section rule | 300 | 0.585 | 0.520 | 0.586 | 0.522 | 0.89 | 385 | 0.000 | 0.107 |
| PubMedBERT selector | 300 | 0.593 | 0.525 | 0.603 | 0.530 | 0.29 | 118 | 0.000 | 0.123 |
| Random, matched | 300 | 0.428 | 0.392 | 0.456 | 0.389 | 0.29 | 117 | 0.000 | 0.067 |
| Lead, matched | 300 | 0.392 | 0.364 | 0.422 | 0.355 | 0.29 | 118 | 0.000 | 0.063 |
| Laya tuned | 300 | 0.570 | 0.508 | 0.575 | 0.516 | 0.32 | 133 | 0.010 | 0.113 |
| Laya base | 300 | 0.561 | 0.502 | 0.554 | 0.507 | 0.36 | 147 | 0.000 | 0.073 |

## Other contrasts (descriptive)

| A − B | Δ SQuAD F1 | 95% CI | Δ original F1 | 95% CI | Δ entity recall | 95% CI |
|---|---:|---|---:|---|---:|---|
| PubMedBERT selector − Lead, matched | +0.201 | +0.179 to +0.223 | +0.161 | +0.141 to +0.181 | +0.181 | +0.158 to +0.204 |
| PubMedBERT selector − Section rule | +0.007 | -0.009 to +0.024 | +0.006 | -0.008 to +0.019 | +0.017 | -0.003 to +0.036 |
| PubMedBERT selector − Laya tuned | +0.023 | +0.007 to +0.038 | +0.017 | +0.003 to +0.031 | +0.028 | +0.011 to +0.046 |
| PubMedBERT selector − Laya base | +0.032 | +0.014 to +0.049 | +0.024 | +0.009 to +0.038 | +0.049 | +0.029 to +0.068 |
| Laya tuned − Full note | -0.026 | -0.045 to -0.007 | -0.021 | -0.036 to -0.005 | -0.023 | -0.043 to -0.002 |
| Section rule − Full note | -0.010 | -0.021 to +0.001 | -0.009 | -0.019 to +0.000 | -0.011 | -0.024 to +0.001 |
| Random, matched − Full note | -0.168 | -0.192 to -0.145 | -0.137 | -0.158 to -0.118 | -0.141 | -0.165 to -0.117 |

## SQuAD F1 by task

| Task | Full note | Section rule | PubMedBERT selector | Random, matched | Lead, matched | Laya tuned | Laya base | H1 Δ (CI) | H2 Δ (CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Question Answering | 0.569 | 0.555 | 0.582 | 0.417 | 0.366 | 0.549 | 0.533 | +0.013 (-0.012 to +0.038) | +0.165 (+0.131 to +0.199) |
| Relation Extraction | 0.566 | 0.560 | 0.566 | 0.447 | 0.413 | 0.547 | 0.526 | -0.000 (-0.026 to +0.025) | +0.118 (+0.081 to +0.157) |
| Temporal Information Extraction | 0.682 | 0.673 | 0.647 | 0.421 | 0.407 | 0.637 | 0.657 | -0.035 (-0.069 to +0.001) | +0.226 (+0.176 to +0.275) |

## Length matching

Per patient, matched context tokens minus the selector's. Near zero on average means H2 compares equal amounts of text.

| Condition | Mean difference | Mean absolute difference | Selector mean | Above target |
|---|---:|---:|---:|---:|
| Random, matched | -0.5 | 1.2 | 117.6 | 16.0% |
| Lead, matched | +0.5 | 8.1 | 117.6 | 51.3% |

## Reproduction check: first 100 patients against ishaan@fb933ed

Same prompt, reader and selector code as the original run, original metric. Descriptive only.

| Condition | n | Original F1 now | Archived | Entity recall % now | Archived | Token reduction % now | Archived |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full note | 100 | 0.5378 | 0.5375 | 59.60 | 59.50 | 0.00 | 0.00 |
| Section rule | 100 | 0.5333 | 0.5336 | 58.93 | 58.93 | 7.93 | 7.93 |
| PubMedBERT selector | 100 | 0.5498 | 0.5478 | 63.41 | 63.37 | 68.57 | 68.57 |

## Repeatability

30 of 30 re-answered (patient, condition) pairs gave an identical answer.
