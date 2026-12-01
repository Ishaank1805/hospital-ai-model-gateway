# Minimization certificate: 20261105T093722Z-c93d7a3-full

**VALID CERTIFICATE**

Selector weights `6d99b9de921c`, reader `Qwen/Qwen2.5-3B-Instruct`, commit `c93d7a3`. Calibration: 500 patients (`62d460df09a6`); test: 300 patients. Confidence 1 − δ = 0.95, Learn-then-Test with fixed-sequence testing from the most conservative threshold.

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
| IDs 21,097 to 60,000 | 148 | +0.037 | +0.026 | +0.051 | 81 | +0.015 | +0.015 | +0.028 |
| IDs 60,001 to 110,000 | 157 | +0.020 | +0.022 | +0.024 | 101 | +0.035 | +0.041 | +0.044 |
| IDs above 110,000 | 195 | +0.006 | +0.014 | +0.035 | 118 | +0.024 | +0.031 | +0.037 |

## Primary certificate

No threshold on the grid was certified for every risk. The rule falls back to sending the full note.

| Threshold | Share of note sent | quality_mean (calibration) | p | degradation_rate (calibration) | p | Certified |
|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 1.00 | +0.009 | 0.062 | 0.020 | 3.1e-12 | no |
| 0.1 | 0.47 | +0.015 | 0.21 | 0.040 | 1.2e-06 | no |
| 0.2 | 0.40 | +0.018 | 0.028 | 0.052 | 0.0002 | no |
| 0.3 | 0.35 | +0.019 | 0.074 | 0.054 | 0.00041 | no |
| 0.4 | 0.32 | +0.020 | 0.11 | 0.052 | 0.0002 | no |
| 0.5 | 0.29 | +0.020 | 0.36 | 0.058 | 0.0015 | no |
| 0.6 | 0.26 | +0.027 | 0.41 | 0.062 | 0.0048 | no |
| 0.7 | 0.23 | +0.036 | 0.53 | 0.078 | 0.15 | no |
| 0.8 | 0.20 | +0.051 | 0.61 | 0.110 | 1 | no |
| 0.9 | 0.15 | +0.079 | 1 | 0.132 | 1 | no |

## Secondary certificate

No threshold on the grid was certified for every risk. The rule falls back to sending the full note.

| Threshold | Share of note sent | quality_mean (calibration) | p | degradation_rate (calibration) | p | safety_omission (calibration) | p | Certified |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 1.00 | +0.009 | 0.062 | 0.020 | 3.1e-12 | 0.000 | 6.4e-09 | no |
| 0.1 | 0.47 | +0.015 | 0.21 | 0.040 | 1.2e-06 | 0.099 | 1 | no |
| 0.2 | 0.40 | +0.018 | 0.028 | 0.052 | 0.0002 | 0.115 | 1 | no |
| 0.3 | 0.35 | +0.019 | 0.074 | 0.054 | 0.00041 | 0.121 | 1 | no |
| 0.4 | 0.32 | +0.020 | 0.11 | 0.052 | 0.0002 | 0.123 | 1 | no |
| 0.5 | 0.29 | +0.020 | 0.36 | 0.058 | 0.0015 | 0.127 | 1 | no |
| 0.6 | 0.26 | +0.027 | 0.41 | 0.062 | 0.0048 | 0.135 | 1 | no |
| 0.7 | 0.23 | +0.036 | 0.53 | 0.078 | 0.15 | 0.141 | 1 | no |
| 0.8 | 0.20 | +0.051 | 0.61 | 0.110 | 1 | 0.145 | 1 | no |
| 0.9 | 0.15 | +0.079 | 1 | 0.132 | 1 | 0.153 | 1 | no |

## Assumptions

- Calibration and future patients are exchangeable: drawn the same way. The guarantee does not cover notes of another kind (another hospital, another language) until recalibrated on them.
- The safety risk uses a lexicon proxy for safety sentences, not Direction 1's tagger.
- Answer quality is SQuAD token F1 against the dataset's reference answer.
