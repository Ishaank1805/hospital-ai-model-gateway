# Delegation study: 20261112T181217Z-75b2523-full

**VALID**

Local model llama3.2-3b; cloud models qwen2.5-7b, qwen2.5-14b, qwen2.5-32b-awq. Test patients; F1 lost is against the same cloud model reading the whole note; shares are of the note's clinical words and sentences that reach the cloud.

## qwen2.5-7b

| Policy | F1 | F1 lost (95% CI) | Words sent | Sentences sent |
|---|---:|---|---:|---:|
| P0: local only, whole note | 0.541 | −0.037 (−0.050 to −0.023) | 0.00 | 0.00 |
| P1: cloud, whole note (reference) | 0.504 | +0.000 (+0.000 to +0.000) | 1.00 | 1.00 |
| P2: cloud, cut note (0.5) | 0.476 | +0.028 (+0.018 to +0.039) | 0.33 | 0.27 |
| P3: rewrite: local facts, cloud answers | 0.487 | +0.017 (+0.007 to +0.028) | 0.18 | 0.17 |
| P4: decompose: cloud plans, local reads | 0.444 | +0.060 (+0.045 to +0.074) | 0.09 | 0.09 |
| P5: local check, escalate on conflict | 0.494 | +0.010 (+0.004 to +0.017) | 0.64 | 0.60 |

P4 asked 2.46 sub-questions on average (fallback to the original question 0.0%); P5 escalated 45.4% of test questions.

## qwen2.5-14b

| Policy | F1 | F1 lost (95% CI) | Words sent | Sentences sent |
|---|---:|---|---:|---:|
| P0: local only, whole note | 0.541 | −0.012 (−0.023 to −0.001) | 0.00 | 0.00 |
| P1: cloud, whole note (reference) | 0.529 | +0.000 (+0.000 to +0.000) | 1.00 | 1.00 |
| P2: cloud, cut note (0.5) | 0.507 | +0.022 (+0.012 to +0.031) | 0.33 | 0.27 |
| P3: rewrite: local facts, cloud answers | 0.513 | +0.016 (+0.005 to +0.026) | 0.18 | 0.17 |
| P4: decompose: cloud plans, local reads | 0.481 | +0.047 (+0.035 to +0.060) | 0.09 | 0.09 |
| P5: local check, escalate on conflict | 0.527 | +0.002 (−0.005 to +0.008) | 0.62 | 0.59 |

P4 asked 2.98 sub-questions on average (fallback to the original question 0.0%); P5 escalated 42.9% of test questions.

## qwen2.5-32b-awq

| Policy | F1 | F1 lost (95% CI) | Words sent | Sentences sent |
|---|---:|---|---:|---:|
| P0: local only, whole note | 0.541 | +0.007 (−0.004 to +0.018) | 0.00 | 0.00 |
| P1: cloud, whole note (reference) | 0.547 | +0.000 (+0.000 to +0.000) | 1.00 | 1.00 |
| P2: cloud, cut note (0.5) | 0.513 | +0.034 (+0.024 to +0.044) | 0.33 | 0.27 |
| P3: rewrite: local facts, cloud answers | 0.509 | +0.038 (+0.028 to +0.048) | 0.18 | 0.17 |
| P4: decompose: cloud plans, local reads | 0.492 | +0.055 (+0.044 to +0.068) | 0.10 | 0.10 |
| P5: local check, escalate on conflict | 0.534 | +0.014 (+0.008 to +0.019) | 0.61 | 0.58 |

P4 asked 2.86 sub-questions on average (fallback to the original question 0.0%); P5 escalated 41.5% of test questions.

## How each policy changes per doubling of cloud model size

| Policy | Words sent | F1 lost | F1 |
|---|---|---|---|
| P2 | +0.000 (−0.000 to +0.000) | +0.003 (−0.003 to +0.008) | +0.017 (+0.012 to +0.022) |
| P3 | −0.000 (−0.000 to +0.000) | +0.010 (+0.004 to +0.016) | +0.010 (+0.006 to +0.014) |
| P4 | +0.006 (+0.004 to +0.008) | −0.002 (−0.009 to +0.006) | +0.021 (+0.015 to +0.027) |
| P5 | −0.011 (−0.021 to −0.002) | +0.002 (−0.001 to +0.005) | +0.018 (+0.013 to +0.022) |

**H1 (the cut note costs more as the cloud model grows): NOT SHOWN**

**H2 (decomposition's disclosure stays flat as the cloud model grows): FLAT**

## H3: decomposition against the cut note (paired, test)

| Cloud model | Words sent, P4 minus P2 | F1 lost, P4 minus P2 | Verdict |
|---|---|---|---|
| qwen2.5-7b | −0.241 (−0.252 to −0.231) | +0.031 (+0.017 to +0.047) | NOT SHOWN |
| qwen2.5-14b | −0.232 (−0.242 to −0.221) | +0.026 (+0.014 to +0.038) | NOT SHOWN |
| qwen2.5-32b-awq | −0.229 (−0.239 to −0.218) | +0.022 (+0.008 to +0.035) | NOT SHOWN |

## Certificates (calibration patients, level 0.0033 per test)

| Cloud model | P0 | P2 | P3 | P4 | P5 |
|---|---|---|---|---|---|
| qwen2.5-7b | certified (−0.033) | no (+0.029) | no (+0.025) | no (+0.059) | certified (+0.004) |
| qwen2.5-14b | no (+0.003) | no (+0.035) | no (+0.030) | no (+0.068) | no (+0.011) |
| qwen2.5-32b-awq | no (+0.013) | no (+0.043) | no (+0.045) | no (+0.064) | no (+0.013) |
