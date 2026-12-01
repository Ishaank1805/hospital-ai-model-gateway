# Selector downstream QA, all test patients: 20261104T212542Z-686b089-smoke

**NO VERDICT: smoke test on 5 patients; not the pinned 300-patient test set**

Rows: 35 of 35. Commit `686b089`. Reader `Qwen/Qwen2.5-3B-Instruct` at `aa8e7253`. Data SHA-256 `96840ce02c13…`, 5 patients. Primary metric: squad_f1; paired bootstrap within task, 10,000 resamples.

## Pre-registered verdicts

| | Contrast | Δ SQuAD F1 | 95% CI | Verdict | Δ original F1 | Δ entity recall |
|---|---|---:|---|---|---:|---:|
| H1 | PubMedBERT selector − Full note (non-inferiority, margin 0.02) | +0.162 | +0.044 to +0.281 | **WITHHELD** | +0.125 | +0.140 |
| H2 | PubMedBERT selector − Random, matched (superiority) | +0.313 | +0.086 to +0.539 | **WITHHELD** | +0.247 | +0.256 |

## Conditions

| Condition | n | SQuAD F1 | Original F1 | Entity recall | ROUGE-L | Share of note sent | Context tokens | Placeholder | Hit 100-token cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full note | 5 | 0.450 | 0.421 | 0.452 | 0.352 | 1.00 | 363 | 0.000 | 0.000 |
| Section rule | 5 | 0.480 | 0.439 | 0.503 | 0.381 | 0.97 | 350 | 0.000 | 0.000 |
| PubMedBERT selector | 5 | 0.612 | 0.546 | 0.591 | 0.534 | 0.30 | 108 | 0.000 | 0.000 |
| Random, matched | 5 | 0.300 | 0.299 | 0.335 | 0.265 | 0.29 | 106 | 0.000 | 0.000 |
| Lead, matched | 5 | 0.251 | 0.254 | 0.262 | 0.231 | 0.30 | 107 | 0.000 | 0.000 |
| Laya tuned | 5 | 0.371 | 0.335 | 0.392 | 0.340 | 0.36 | 134 | 0.000 | 0.000 |
| Laya base | 5 | 0.407 | 0.367 | 0.360 | 0.330 | 0.45 | 163 | 0.000 | 0.000 |

## Other contrasts (descriptive)

| A − B | Δ SQuAD F1 | 95% CI | Δ original F1 | 95% CI | Δ entity recall | 95% CI |
|---|---:|---|---:|---|---:|---|
| PubMedBERT selector − Lead, matched | +0.362 | +0.138 to +0.586 | +0.292 | +0.106 to +0.477 | +0.330 | +0.087 to +0.573 |
| PubMedBERT selector − Section rule | +0.132 | +0.044 to +0.220 | +0.107 | +0.049 to +0.165 | +0.088 | +0.004 to +0.173 |
| PubMedBERT selector − Laya tuned | +0.241 | +0.146 to +0.368 | +0.211 | +0.131 to +0.340 | +0.199 | +0.056 to +0.328 |
| PubMedBERT selector − Laya base | +0.205 | +0.025 to +0.385 | +0.179 | +0.033 to +0.335 | +0.232 | +0.050 to +0.413 |
| Laya tuned − Full note | -0.079 | -0.167 to +0.009 | -0.086 | -0.199 to +0.020 | -0.059 | -0.205 to +0.087 |
| Section rule − Full note | +0.030 | +0.000 to +0.060 | +0.018 | +0.000 to +0.036 | +0.052 | +0.000 to +0.104 |
| Random, matched − Full note | -0.150 | -0.289 to -0.011 | -0.123 | -0.231 to -0.014 | -0.116 | -0.258 to +0.026 |

## SQuAD F1 by task

| Task | Full note | Section rule | PubMedBERT selector | Random, matched | Lead, matched | Laya tuned | Laya base | H1 Δ (CI) | H2 Δ (CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Question Answering | 0.280 | 0.356 | 0.527 | 0.204 | 0.101 | 0.307 | 0.305 | +0.247 (+0.053 to +0.441) | +0.323 (-0.035 to +0.682) |
| Relation Extraction | 0.564 | 0.564 | 0.669 | 0.364 | 0.351 | 0.414 | 0.476 | +0.106 (+0.007 to +0.212) | +0.305 (+0.112 to +0.528) |

## Length matching

Per patient, matched context tokens minus the selector's. Near zero on average means H2 compares equal amounts of text.

| Condition | Mean difference | Mean absolute difference | Selector mean | Above target |
|---|---:|---:|---:|---:|
| Random, matched | -1.8 | 1.8 | 108.2 | 0.0% |
| Lead, matched | -1.0 | 6.2 | 108.2 | 20.0% |

## Reproduction check: first 100 patients against ishaan@fb933ed

Same prompt, reader and selector code as the original run, original metric. Descriptive only.

| Condition | n | Original F1 now | Archived | Entity recall % now | Archived | Token reduction % now | Archived |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full note | 5 | 0.4215 | 0.5375 | 45.16 | 59.50 | 0.00 | 0.00 |
| Section rule | 5 | 0.4394 | 0.5336 | 50.34 | 58.93 | 2.87 | 7.93 |
| PubMedBERT selector | 5 | 0.5461 | 0.5478 | 59.15 | 63.37 | 70.92 | 68.57 |

## Repeatability

30 of 30 re-answered (patient, condition) pairs gave an identical answer.
