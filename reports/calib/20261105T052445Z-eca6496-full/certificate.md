# Minimization certificate: 20261105T052445Z-eca6496-full

**VALID CERTIFICATE**

Selector weights `6d99b9de921c`, reader `Qwen/Qwen2.5-3B-Instruct`, commit `eca6496`. Calibration: 500 patients (`33736b3cad2c`); test: 300 patients. Confidence 1 − δ = 0.95, Learn-then-Test with fixed-sequence testing from the most conservative threshold.

## Primary certificate

Chosen threshold: **0.0**, the certified threshold that sends least. With probability at least 0.95 over the draw of the calibration patients, on new patients drawn the same way:

- average drop in SQuAD F1 against the full note is at most 0.02
- share of answers whose F1 drops by more than 0.25 is at most 0.1

| Threshold | Share of note sent | quality_mean (calibration) | p | degradation_rate (calibration) | p | Certified |
|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 1.00 | +0.000 | 0.0031 | 0.014 | 1.3e-14 | yes |
| 0.1 | 0.49 | +0.025 | 0.87 | 0.038 | 4.5e-07 | no |
| 0.2 | 0.40 | +0.027 | 0.64 | 0.044 | 8.1e-06 | no |
| 0.3 | 0.35 | +0.033 | 0.54 | 0.054 | 0.00041 | no |
| 0.4 | 0.32 | +0.030 | 0.6 | 0.056 | 0.0008 | no |
| 0.5 | 0.29 | +0.035 | 0.62 | 0.062 | 0.0048 | no |
| 0.6 | 0.26 | +0.044 | 0.99 | 0.068 | 0.022 | no |
| 0.7 | 0.23 | +0.040 | 0.92 | 0.066 | 0.013 | no |
| 0.8 | 0.19 | +0.051 | 0.96 | 0.078 | 0.15 | no |
| 0.9 | 0.14 | +0.070 | 0.95 | 0.100 | 1 | no |

Check on the 300 test patients at threshold 0.0 (share of note sent 1.00):

| Risk | Target | Observed | 95% CI | Within target |
|---|---:|---:|---|---|
| average drop in SQuAD F1 against the full note | 0.02 | 0.007 | -0.003 to 0.017 | yes |
| share of answers whose F1 drops by more than 0.25 | 0.1 | 0.017 | 0.003 to 0.033 | yes |

One test set can exceed a target by chance even when the guarantee holds; the guarantee is about the expected risk, at the stated confidence.

## Secondary certificate

Chosen threshold: **0.0**, the certified threshold that sends least. With probability at least 0.95 over the draw of the calibration patients, on new patients drawn the same way:

- average drop in SQuAD F1 against the full note is at most 0.02
- share of answers whose F1 drops by more than 0.25 is at most 0.1
- share of the note's safety sentences left out (lexicon proxy) is at most 0.05

| Threshold | Share of note sent | quality_mean (calibration) | p | degradation_rate (calibration) | p | safety_omission (calibration) | p | Certified |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 1.00 | +0.000 | 0.0031 | 0.014 | 1.3e-14 | 0.000 | 6.4e-09 | yes |
| 0.1 | 0.49 | +0.025 | 0.87 | 0.038 | 4.5e-07 | 0.100 | 1 | no |
| 0.2 | 0.40 | +0.027 | 0.64 | 0.044 | 8.1e-06 | 0.117 | 1 | no |
| 0.3 | 0.35 | +0.033 | 0.54 | 0.054 | 0.00041 | 0.123 | 1 | no |
| 0.4 | 0.32 | +0.030 | 0.6 | 0.056 | 0.0008 | 0.124 | 1 | no |
| 0.5 | 0.29 | +0.035 | 0.62 | 0.062 | 0.0048 | 0.128 | 1 | no |
| 0.6 | 0.26 | +0.044 | 0.99 | 0.068 | 0.022 | 0.132 | 1 | no |
| 0.7 | 0.23 | +0.040 | 0.92 | 0.066 | 0.013 | 0.141 | 1 | no |
| 0.8 | 0.19 | +0.051 | 0.96 | 0.078 | 0.15 | 0.144 | 1 | no |
| 0.9 | 0.14 | +0.070 | 0.95 | 0.100 | 1 | 0.150 | 1 | no |

Check on the 300 test patients at threshold 0.0 (share of note sent 1.00):

| Risk | Target | Observed | 95% CI | Within target |
|---|---:|---:|---|---|
| average drop in SQuAD F1 against the full note | 0.02 | 0.007 | -0.003 to 0.017 | yes |
| share of answers whose F1 drops by more than 0.25 | 0.1 | 0.017 | 0.003 to 0.033 | yes |
| share of the note's safety sentences left out (lexicon proxy) | 0.05 | 0.000 | 0.000 to 0.000 | yes |

One test set can exceed a target by chance even when the guarantee holds; the guarantee is about the expected risk, at the stated confidence.

## Assumptions

- Calibration and future patients are exchangeable: drawn the same way. The guarantee does not cover notes of another kind (another hospital, another language) until recalibrated on them.
- The safety risk uses a lexicon proxy for safety sentences, not Direction 1's tagger.
- Answer quality is SQuAD token F1 against the dataset's reference answer.
