# Minimization certificate: 20261105T050429Z-eca6496-smoke

**NOT VALID: smoke test on 20 patients per set**

Selector weights `6d99b9de921c`, reader `Qwen/Qwen2.5-3B-Instruct`, commit `eca6496`. Calibration: 20 patients (`33736b3cad2c`); test: 20 patients. Confidence 1 − δ = 0.95, Learn-then-Test with fixed-sequence testing from the most conservative threshold.

## Primary certificate

No threshold on the grid was certified for every risk. The rule falls back to sending the full note.

| Threshold | Share of note sent | quality_mean (calibration) | p | degradation_rate (calibration) | p | Certified |
|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 1.00 | +0.026 | 0.99 | 0.050 | 0.72 | no |
| 0.1 | 0.51 | +0.080 | 1 | 0.150 | 1 | no |
| 0.2 | 0.43 | +0.066 | 0.99 | 0.100 | 1 | no |
| 0.3 | 0.38 | +0.073 | 0.99 | 0.100 | 1 | no |
| 0.4 | 0.36 | +0.054 | 0.99 | 0.100 | 1 | no |
| 0.5 | 0.32 | +0.065 | 1 | 0.100 | 1 | no |
| 0.6 | 0.29 | +0.053 | 0.99 | 0.100 | 1 | no |
| 0.7 | 0.24 | +0.034 | 0.99 | 0.100 | 1 | no |
| 0.8 | 0.21 | +0.022 | 0.99 | 0.100 | 1 | no |
| 0.9 | 0.15 | +0.045 | 0.99 | 0.100 | 1 | no |

## Secondary certificate

No threshold on the grid was certified for every risk. The rule falls back to sending the full note.

| Threshold | Share of note sent | quality_mean (calibration) | p | degradation_rate (calibration) | p | safety_omission (calibration) | p | Certified |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 1.00 | +0.026 | 0.99 | 0.050 | 0.72 | 0.000 | 0.75 | no |
| 0.1 | 0.51 | +0.080 | 1 | 0.150 | 1 | 0.100 | 1 | no |
| 0.2 | 0.43 | +0.066 | 0.99 | 0.100 | 1 | 0.100 | 1 | no |
| 0.3 | 0.38 | +0.073 | 0.99 | 0.100 | 1 | 0.117 | 1 | no |
| 0.4 | 0.36 | +0.054 | 0.99 | 0.100 | 1 | 0.117 | 1 | no |
| 0.5 | 0.32 | +0.065 | 1 | 0.100 | 1 | 0.117 | 1 | no |
| 0.6 | 0.29 | +0.053 | 0.99 | 0.100 | 1 | 0.133 | 1 | no |
| 0.7 | 0.24 | +0.034 | 0.99 | 0.100 | 1 | 0.158 | 1 | no |
| 0.8 | 0.21 | +0.022 | 0.99 | 0.100 | 1 | 0.158 | 1 | no |
| 0.9 | 0.15 | +0.045 | 0.99 | 0.100 | 1 | 0.158 | 1 | no |

## Assumptions

- Calibration and future patients are exchangeable: drawn the same way. The guarantee does not cover notes of another kind (another hospital, another language) until recalibrated on them.
- The safety risk uses a lexicon proxy for safety sentences, not Direction 1's tagger.
- Answer quality is SQuAD token F1 against the dataset's reference answer.
