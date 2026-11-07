# Selector downstream QA, fresh test set: 20261107T134406Z-d8e6811-smoke-wide

**NO VERDICT: smoke test on 5 patients; not the pinned fresh test set**

Rows: 25 of 25. Selector `wide`. Commit `d8e6811`. Reader `Qwen/Qwen2.5-3B-Instruct` at `aa8e7253`. Data SHA-256 `b93541923d98…`, 5 patients. Primary metric: squad_f1; paired bootstrap within task, 10,000 resamples.

## Pre-registered verdicts

| | Contrast | Δ SQuAD F1 | 95% CI | Verdict | Δ original F1 | Δ entity recall |
|---|---|---:|---|---|---:|---:|
| H1 | PubMedBERT selector − Full note (non-inferiority, margin 0.02) | -0.072 | -0.112 to -0.011 | **WITHHELD** | -0.048 | -0.112 |
| H2 | PubMedBERT selector − Random, matched (superiority) | +0.213 | +0.158 to +0.317 | **WITHHELD** | +0.168 | +0.149 |

## Conditions

| Condition | n | SQuAD F1 | Original F1 | Entity recall | ROUGE-L | Share of note sent | Context tokens | Placeholder | Hit 100-token cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full note | 5 | 0.703 | 0.628 | 0.749 | 0.706 | 1.00 | 424 | 0.000 | 0.200 |
| Section rule | 5 | 0.719 | 0.640 | 0.767 | 0.718 | 0.93 | 396 | 0.000 | 0.200 |
| PubMedBERT selector | 5 | 0.631 | 0.580 | 0.638 | 0.636 | 0.25 | 99 | 0.000 | 0.000 |
| Random, matched | 5 | 0.418 | 0.412 | 0.489 | 0.415 | 0.25 | 99 | 0.000 | 0.000 |
| Lead, matched | 5 | 0.403 | 0.370 | 0.460 | 0.351 | 0.24 | 97 | 0.000 | 0.200 |

## Other contrasts (descriptive)

| A − B | Δ SQuAD F1 | 95% CI | Δ original F1 | 95% CI | Δ entity recall | 95% CI |
|---|---:|---|---:|---|---:|---|
| PubMedBERT selector − Lead, matched | +0.228 | +0.109 to +0.379 | +0.210 | +0.118 to +0.332 | +0.177 | +0.017 to +0.350 |
| PubMedBERT selector − Section rule | -0.088 | -0.128 to -0.027 | -0.061 | -0.097 to -0.005 | -0.130 | -0.186 to -0.059 |
| Section rule − Full note | +0.016 | +0.016 to +0.016 | +0.013 | +0.013 to +0.013 | +0.018 | +0.018 to +0.018 |
| Random, matched − Full note | -0.285 | -0.410 to -0.176 | -0.216 | -0.311 to -0.128 | -0.260 | -0.360 to -0.147 |

## SQuAD F1 by task

| Task | Full note | Section rule | PubMedBERT selector | Random, matched | Lead, matched | H1 Δ (CI) | H2 Δ (CI) |
|---|---:|---:|---:|---:|---:|---|---|
| Question Answering | 0.580 | 0.580 | 0.487 | 0.395 | 0.394 | -0.093 (-0.160 to +0.009) | +0.092 (+0.000 to +0.265) |
| Relation Extraction | 0.800 | 0.880 | 0.720 | 0.600 | 0.500 | -0.080 (-0.080 to -0.080) | +0.120 (+0.120 to +0.120) |
| Temporal Information Extraction | 0.974 | 0.974 | 0.974 | 0.304 | 0.333 | +0.000 (+0.000 to +0.000) | +0.670 (+0.670 to +0.670) |

## Length matching

Per patient, matched context tokens minus the selector's. Near zero on average means H2 compares equal amounts of text.

| Condition | Mean difference | Mean absolute difference | Selector mean | Above target |
|---|---:|---:|---:|---:|
| Random, matched | +0.0 | 0.4 | 99.2 | 20.0% |
| Lead, matched | -1.8 | 12.2 | 99.2 | 20.0% |

## By patient-ID band (descriptive)

The selector was trained on patients with IDs up to 21,096; the bands show whether its effect holds further along the dataset.

| Band | n | H1 Δ SQuAD F1 (CI) | H2 Δ SQuAD F1 (CI) |
|---|---:|---|---|
| IDs 21,097 to 60,000 | 1 | +0.009 (+0.009 to +0.009) | +0.011 (+0.011 to +0.011) |
| IDs 60,001 to 110,000 | 2 | -0.120 (-0.120 to -0.120) | +0.060 (+0.060 to +0.060) |
| IDs above 110,000 | 2 | -0.064 (-0.064 to -0.064) | +0.467 (+0.467 to +0.467) |

## Repeatability

25 of 25 re-answered (patient, condition) pairs gave an identical answer.
