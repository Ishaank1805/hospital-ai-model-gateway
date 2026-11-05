# Selector downstream QA, fresh test set: 20261105T090304Z-c93d7a3-smoke

**NO VERDICT: smoke test on 5 patients; not the pinned fresh test set**

Rows: 25 of 25. Commit `c93d7a3`. Reader `Qwen/Qwen2.5-3B-Instruct` at `aa8e7253`. Data SHA-256 `b93541923d98…`, 5 patients. Primary metric: squad_f1; paired bootstrap within task, 10,000 resamples.

## Pre-registered verdicts

| | Contrast | Δ SQuAD F1 | 95% CI | Verdict | Δ original F1 | Δ entity recall |
|---|---|---:|---|---|---:|---:|
| H1 | PubMedBERT selector − Full note (non-inferiority, margin 0.02) | -0.089 | -0.169 to -0.028 | **WITHHELD** | -0.070 | -0.020 |
| H2 | PubMedBERT selector − Random, matched (superiority) | +0.232 | +0.158 to +0.295 | **WITHHELD** | +0.187 | +0.331 |

## Conditions

| Condition | n | SQuAD F1 | Original F1 | Entity recall | ROUGE-L | Share of note sent | Context tokens | Placeholder | Hit 100-token cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full note | 5 | 0.703 | 0.628 | 0.749 | 0.706 | 1.00 | 424 | 0.000 | 0.200 |
| Section rule | 5 | 0.719 | 0.640 | 0.767 | 0.718 | 0.93 | 396 | 0.000 | 0.200 |
| PubMedBERT selector | 5 | 0.615 | 0.558 | 0.729 | 0.586 | 0.28 | 119 | 0.000 | 0.200 |
| Random, matched | 5 | 0.382 | 0.371 | 0.398 | 0.388 | 0.28 | 119 | 0.000 | 0.000 |
| Lead, matched | 5 | 0.410 | 0.383 | 0.481 | 0.406 | 0.27 | 116 | 0.000 | 0.200 |

## Other contrasts (descriptive)

| A − B | Δ SQuAD F1 | 95% CI | Δ original F1 | 95% CI | Δ entity recall | 95% CI |
|---|---:|---|---:|---|---:|---|
| PubMedBERT selector − Lead, matched | +0.205 | +0.133 to +0.321 | +0.174 | +0.116 to +0.273 | +0.248 | +0.194 to +0.338 |
| PubMedBERT selector − Section rule | -0.105 | -0.185 to -0.044 | -0.083 | -0.144 to -0.049 | -0.038 | -0.137 to +0.039 |
| Section rule − Full note | +0.016 | +0.016 to +0.016 | +0.013 | +0.013 to +0.013 | +0.018 | +0.018 to +0.018 |
| Random, matched − Full note | -0.321 | -0.464 to -0.186 | -0.257 | -0.369 to -0.147 | -0.351 | -0.451 to -0.238 |

## SQuAD F1 by task

| Task | Full note | Section rule | PubMedBERT selector | Random, matched | Lead, matched | H1 Δ (CI) | H2 Δ (CI) |
|---|---:|---:|---:|---:|---:|---|---|
| Question Answering | 0.580 | 0.580 | 0.587 | 0.427 | 0.436 | +0.007 (-0.128 to +0.107) | +0.160 (+0.036 to +0.265) |
| Relation Extraction | 0.800 | 0.880 | 0.512 | 0.231 | 0.462 | -0.288 (-0.288 to -0.288) | +0.281 (+0.281 to +0.281) |
| Temporal Information Extraction | 0.974 | 0.974 | 0.800 | 0.400 | 0.279 | -0.174 (-0.174 to -0.174) | +0.400 (+0.400 to +0.400) |

## Length matching

Per patient, matched context tokens minus the selector's. Near zero on average means H2 compares equal amounts of text.

| Condition | Mean difference | Mean absolute difference | Selector mean | Above target |
|---|---:|---:|---:|---:|
| Random, matched | -0.4 | 0.4 | 119.0 | 0.0% |
| Lead, matched | -3.4 | 5.0 | 119.0 | 40.0% |

## By patient-ID band (descriptive)

The selector was trained on patients with IDs up to 21,096; the bands show whether its effect holds further along the dataset.

| Band | n | H1 Δ SQuAD F1 (CI) | H2 Δ SQuAD F1 (CI) |
|---|---:|---|---|
| IDs 21,097 to 60,000 | 1 | +0.107 (+0.107 to +0.107) | +0.036 (+0.036 to +0.036) |
| IDs 60,001 to 110,000 | 2 | -0.124 (-0.124 to -0.124) | +0.230 (+0.230 to +0.230) |
| IDs above 110,000 | 2 | -0.151 (-0.151 to -0.151) | +0.332 (+0.332 to +0.332) |

## Repeatability

25 of 25 re-answered (patient, condition) pairs gave an identical answer.
