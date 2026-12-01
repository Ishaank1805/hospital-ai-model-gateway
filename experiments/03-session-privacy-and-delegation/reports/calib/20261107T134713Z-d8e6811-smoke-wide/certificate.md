# Minimization certificate: 20261107T134713Z-d8e6811-smoke-wide

**NOT VALID: smoke test on 20 patients per set**

Selector `wide`, weights `64343c3008a5`, reader `Qwen/Qwen2.5-3B-Instruct`, commit `d8e6811`. Calibration: 20 patients (`62d460df09a6`); test: 20 patients. Confidence 1 − δ = 0.95, Learn-then-Test with fixed-sequence testing from the most conservative threshold.

## Are calibration and test patients drawn alike?

The guarantee carries over only to patients drawn like the calibration patients.

| Measure | Calibration | Test |
|---|---|---|
| Patients | 20 | 20 |
| Share Question Answering | 55% | 50% |
| Share Relation Extraction | 35% | 35% |
| Share Temporal Information Extraction | 10% | 15% |
| Note characters, 10th/50th/90th percentile | 1420 / 1728 / 2736 | 1390 / 1671 / 2291 |
| Patient IDs, min/median/max | 28,492 / 102,275 / 159,930 | 21,174 / 106,067 / 163,668 |
| Inside the other set's ID range | 100% | 85% |
| Pass the original 80% answer-alignment filter | 100% | 100% |

Note-length KS statistic 0.2 (p about 0.8987).

**Differences found:**

- task mix differs (Question Answering: 55% against 50%)

## F1 lost against the full note, by patient-ID band (descriptive)

| Band | Calibration n | at 0.3 | at 0.5 | at 0.7 | Test n | at 0.3 | at 0.5 | at 0.7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IDs 21,097 to 60,000 | 7 | +0.055 | +0.026 | +0.029 | 5 | +0.016 | +0.035 | +0.002 |
| IDs 60,001 to 110,000 | 4 | -0.022 | -0.014 | -0.078 | 6 | +0.036 | +0.083 | +0.175 |
| IDs above 110,000 | 9 | -0.008 | -0.001 | +0.017 | 9 | +0.066 | +0.056 | +0.078 |

## Primary certificate

No threshold on the grid was certified for every risk. The rule falls back to sending the full note.

| Threshold | Share of note sent | quality_mean (calibration) | p | degradation_rate (calibration) | p | Certified |
|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 0.99 | -0.003 | 0.95 | 0.000 | 0.12 | no |
| 0.1 | 0.56 | -0.011 | 0.89 | 0.000 | 0.12 | no |
| 0.2 | 0.46 | -0.018 | 0.86 | 0.000 | 0.12 | no |
| 0.3 | 0.42 | +0.011 | 1 | 0.000 | 0.12 | no |
| 0.4 | 0.36 | +0.006 | 0.99 | 0.050 | 0.72 | no |
| 0.5 | 0.31 | +0.006 | 0.99 | 0.050 | 0.72 | no |
| 0.6 | 0.24 | +0.011 | 1 | 0.050 | 0.72 | no |
| 0.7 | 0.21 | +0.002 | 0.98 | 0.050 | 0.72 | no |
| 0.8 | 0.17 | +0.007 | 1 | 0.050 | 0.72 | no |
| 0.9 | 0.13 | +0.059 | 1 | 0.100 | 1 | no |

## Secondary certificate

No threshold on the grid was certified for every risk. The rule falls back to sending the full note.

| Threshold | Share of note sent | quality_mean (calibration) | p | degradation_rate (calibration) | p | safety_omission (calibration) | p | Certified |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 0.99 | -0.003 | 0.95 | 0.000 | 0.12 | 0.000 | 0.75 | no |
| 0.1 | 0.56 | -0.011 | 0.89 | 0.000 | 0.12 | 0.000 | 0.75 | no |
| 0.2 | 0.46 | -0.018 | 0.86 | 0.000 | 0.12 | 0.000 | 0.75 | no |
| 0.3 | 0.42 | +0.011 | 1 | 0.000 | 0.12 | 0.000 | 0.75 | no |
| 0.4 | 0.36 | +0.006 | 0.99 | 0.050 | 0.72 | 0.000 | 0.75 | no |
| 0.5 | 0.31 | +0.006 | 0.99 | 0.050 | 0.72 | 0.000 | 0.75 | no |
| 0.6 | 0.24 | +0.011 | 1 | 0.050 | 0.72 | 0.000 | 0.75 | no |
| 0.7 | 0.21 | +0.002 | 0.98 | 0.050 | 0.72 | 0.000 | 0.75 | no |
| 0.8 | 0.17 | +0.007 | 1 | 0.050 | 0.72 | 0.050 | 0.98 | no |
| 0.9 | 0.13 | +0.059 | 1 | 0.100 | 1 | 0.050 | 0.98 | no |

## Assumptions

- Calibration and future patients are exchangeable: drawn the same way. The guarantee does not cover notes of another kind (another hospital, another language) until recalibrated on them.
- The safety risk uses a lexicon proxy for safety sentences, not Direction 1's tagger.
- Answer quality is SQuAD token F1 against the dataset's reference answer.
