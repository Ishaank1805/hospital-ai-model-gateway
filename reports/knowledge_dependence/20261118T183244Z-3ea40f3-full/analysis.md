# Knowledge dependence, first experiment: 20261118T183244Z-3ea40f3-full

**VALID**

**Gate 1: ABANDON** (flip-rate verdict FAILS; moderator signal yes)

## A. Flip rates (ceiling-free capability tax)

Among items a reader answers correctly with the whole record, the share of the 10, 20, 30 and 50% cuts it gets wrong; slope per doubling of size, 95% interval resampling patients. Gain rate: among items it gets wrong, the share of cuts it gets right.

| Family | Flip-rate slope | Verdict | Flip rate by reader | Gain-rate slope |
|---|---|---|---|---|
| qwen2.5 (primary) | −0.026 (−0.033 to −0.019) | **FAILS** | qwen2.5-0.5b 0.26, qwen2.5-1.5b 0.11, qwen2.5-3b 0.13, qwen2.5-7b 0.07, qwen2.5-14b-awq 0.05, qwen2.5-32b-awq 0.07 | −0.003 (−0.019 to +0.014) |
| llama3 | −0.031 (−0.062 to −0.004) | **FAILS** | llama3.2-1b 0.21, llama3.2-3b 0.11, llama3.1-8b 0.11 | +0.026 (−0.003 to +0.060) |
| gemma3 | −0.038 (−0.056 to −0.020) | **FAILS** | gemma3-1b 0.27, gemma3-4b 0.10, gemma3-12b 0.10 | +0.020 (−0.007 to +0.045) |

## B. Closed-book accuracy and the power check

| Reader | Closed-book accuracy | Items correct |
|---|---:|---:|
| qwen2.5-0.5b | 0.235 | 94 |
| qwen2.5-1.5b | 0.362 | 145 |
| qwen2.5-3b | 0.315 | 126 |
| qwen2.5-7b | 0.380 | 152 |
| qwen2.5-14b-awq | 0.375 | 150 |
| qwen2.5-32b-awq | 0.415 | 166 |
| llama3.2-1b | 0.190 | 76 |
| llama3.2-3b | 0.340 | 136 |
| llama3.1-8b | 0.025 | 10 |
| gemma3-1b | 0.177 | 71 |
| gemma3-4b | 0.323 | 129 |
| gemma3-12b | 0.422 | 169 |

Power check: qwen2.5-32b-awq answers 166 items correctly without the record (minimum 60): **OK**.

## C. Moderation by closed-book answerability (primary family)

Interaction of size and closed-book correctness on the flip rate: +0.012 (−0.005 to +0.031); **NOT SHOWN** (43% of rows answerable without the record).

## D. Evidence-only loss

Evidence located for 400 of 400 items; evidence contexts average 2% of the record's words.

| Reader | Whole minus evidence-only accuracy (95% CI) | Verdict |
|---|---|---|
| qwen2.5-7b | +0.037 (−0.033 to +0.110) | NOT SHOWN |
| qwen2.5-14b-awq | +0.033 (−0.018 to +0.080) | NOT SHOWN |
| qwen2.5-32b-awq | +0.077 (+0.033 to +0.125) | ABOVE ZERO |
| llama3.1-8b | +0.007 (−0.033 to +0.050) | NOT SHOWN |
| gemma3-12b | +0.005 (−0.035 to +0.052) | NOT SHOWN |

## E. Gold-option log-probability (descriptive)

| Reader | Closed | Evidence | 30% cut | Whole | Closed − whole | Evidence − whole | 30% − whole |
|---|---:|---:|---:|---:|---|---|---|
| qwen2.5-7b | -6.34 | -3.24 | -2.40 | -2.11 | −4.23 (−4.92 to −3.54) | −1.13 (−1.87 to −0.41) | −0.29 (−0.63 to +0.01) |
| qwen2.5-14b-awq | -6.14 | -3.39 | -2.34 | -2.07 | −4.07 (−4.95 to −3.16) | −1.32 (−1.99 to −0.65) | −0.27 (−0.77 to +0.21) |
| qwen2.5-32b-awq | -6.15 | -2.99 | -1.61 | -1.28 | −4.87 (−5.73 to −4.06) | −1.71 (−2.37 to −1.10) | −0.33 (−0.53 to −0.13) |
| llama3.1-8b | -1.73 | -0.89 | -0.66 | -0.70 | −1.02 (−1.18 to −0.86) | −0.18 (−0.32 to −0.04) | +0.04 (−0.04 to +0.14) |
| gemma3-12b | -3.89 | -2.12 | -1.77 | -1.65 | −2.24 (−2.71 to −1.80) | −0.48 (−0.83 to −0.14) | −0.12 (−0.44 to +0.23) |
