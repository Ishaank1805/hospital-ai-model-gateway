# Minimization certificate: 20261107T135542Z-d8e6811-full-wide

**VALID CERTIFICATE**

Selector `wide`, weights `64343c3008a5`, reader `Qwen/Qwen2.5-3B-Instruct`, commit `d8e6811`. Calibration: 500 patients (`62d460df09a6`); test: 300 patients. Confidence 1 − δ = 0.95, Learn-then-Test with fixed-sequence testing from the most conservative threshold.

## Are calibration and test patients drawn alike?

The guarantee carries over only to patients drawn like the calibration patients.

| Measure | Calibration | Test |
|---|---|---|
| Patients | 500 | 300 |
| Share Question Answering | 42% | 42% |
| Share Relation Extraction | 33% | 33% |
| Share Temporal Information Extraction | 25% | 25% |
| Note characters, 10th/50th/90th percentile | 1262 / 1851 / 2642 | 1228 / 1814 / 2552 |
| Patient IDs, min/median/max | 21,509 / 90,723 / 167,016 | 21,174 / 94,079 / 166,635 |
| Inside the other set's ID range | 100% | 99% |
| Pass the original 80% answer-alignment filter | 100% | 100% |

Note-length KS statistic 0.066 (p about 0.3905).

## F1 lost against the full note, by patient-ID band (descriptive)

| Band | Calibration n | at 0.3 | at 0.5 | at 0.7 | Test n | at 0.3 | at 0.5 | at 0.7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IDs 21,097 to 60,000 | 148 | +0.044 | +0.052 | +0.058 | 81 | +0.023 | +0.018 | +0.027 |
| IDs 60,001 to 110,000 | 157 | +0.021 | +0.029 | +0.030 | 101 | +0.018 | +0.048 | +0.060 |
| IDs above 110,000 | 195 | -0.004 | +0.009 | +0.024 | 118 | +0.024 | +0.040 | +0.063 |

## Primary certificate

No threshold on the grid was certified for every risk. The rule falls back to sending the full note.

| Threshold | Share of note sent | quality_mean (calibration) | p | degradation_rate (calibration) | p | Certified |
|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 1.00 | +0.010 | 0.096 | 0.024 | 7.2e-11 | no |
| 0.1 | 0.55 | +0.022 | 0.61 | 0.058 | 0.0015 | no |
| 0.2 | 0.43 | +0.020 | 0.29 | 0.060 | 0.0027 | no |
| 0.3 | 0.37 | +0.018 | 0.17 | 0.048 | 4.4e-05 | no |
| 0.4 | 0.33 | +0.022 | 0.47 | 0.068 | 0.022 | no |
| 0.5 | 0.29 | +0.028 | 0.58 | 0.076 | 0.11 | no |
| 0.6 | 0.26 | +0.032 | 0.98 | 0.068 | 0.022 | no |
| 0.7 | 0.23 | +0.036 | 0.69 | 0.076 | 0.11 | no |
| 0.8 | 0.19 | +0.054 | 0.98 | 0.104 | 1 | no |
| 0.9 | 0.14 | +0.091 | 1 | 0.158 | 1 | no |

## Secondary certificate

No threshold on the grid was certified for every risk. The rule falls back to sending the full note.

| Threshold | Share of note sent | quality_mean (calibration) | p | degradation_rate (calibration) | p | safety_omission (calibration) | p | Certified |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 1.00 | +0.010 | 0.096 | 0.024 | 7.2e-11 | 0.000 | 6.4e-09 | no |
| 0.1 | 0.55 | +0.022 | 0.61 | 0.058 | 0.0015 | 0.092 | 1 | no |
| 0.2 | 0.43 | +0.020 | 0.29 | 0.060 | 0.0027 | 0.116 | 1 | no |
| 0.3 | 0.37 | +0.018 | 0.17 | 0.048 | 4.4e-05 | 0.123 | 1 | no |
| 0.4 | 0.33 | +0.022 | 0.47 | 0.068 | 0.022 | 0.132 | 1 | no |
| 0.5 | 0.29 | +0.028 | 0.58 | 0.076 | 0.11 | 0.138 | 1 | no |
| 0.6 | 0.26 | +0.032 | 0.98 | 0.068 | 0.022 | 0.141 | 1 | no |
| 0.7 | 0.23 | +0.036 | 0.69 | 0.076 | 0.11 | 0.146 | 1 | no |
| 0.8 | 0.19 | +0.054 | 0.98 | 0.104 | 1 | 0.155 | 1 | no |
| 0.9 | 0.14 | +0.091 | 1 | 0.158 | 1 | 0.163 | 1 | no |

## Assumptions

- Calibration and future patients are exchangeable: drawn the same way. The guarantee does not cover notes of another kind (another hospital, another language) until recalibrated on them.
- The safety risk uses a lexicon proxy for safety sentences, not Direction 1's tagger.
- Answer quality is SQuAD token F1 against the dataset's reference answer.
