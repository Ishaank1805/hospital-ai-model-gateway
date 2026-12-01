# LongHealth delegation study: 20261116T153518Z-16a1049-full

**VALID**

Local model llama3.2-3b. Accuracy by the benchmark's rule, with 95% intervals from resampling patients. Words sent: share of the documents' clinical words that reach the expert. Evidence: share of the gold evidence's words that reach it (T1).

## T1, expert qwen2.5-7b

| Policy | Accuracy (95% CI) | Words sent | Evidence sent | Parsed |
|---|---|---:|---:|---:|
| P0: local only | 0.620 (0.552 to 0.685) | 0.00 | 0.00 | 100% |
| P1: expert, whole documents | 0.738 (0.688 to 0.785) | 1.00 | 1.00 | 100% |
| P2: expert, BM25 cut (30%) | 0.745 (0.690 to 0.797) | 0.39 | 0.89 | 100% |
| P3: rewrite: local facts | 0.688 (0.627 to 0.745) | 0.02 | 0.58 | 100% |
| P4: decompose: expert plans, local reads | 0.482 (0.420 to 0.547) | 0.01 | 0.36 | 97% |
| P5: cut, escalate on disagreement | 0.740 (0.682 to 0.795) | 0.58 | 0.94 | 100% |
| LADDER: ladder: decompose, cut, whole | 0.720 (0.662 to 0.775) | 0.36 | 0.74 | 100% |

Ladder ended at decompose 47%, cut 28%, whole 25%.

## T1, expert qwen2.5-14b-awq

| Policy | Accuracy (95% CI) | Words sent | Evidence sent | Parsed |
|---|---|---:|---:|---:|
| P0: local only | 0.620 (0.552 to 0.685) | 0.00 | 0.00 | 100% |
| P1: expert, whole documents | 0.782 (0.738 to 0.825) | 1.00 | 1.00 | 100% |
| P2: expert, BM25 cut (30%) | 0.800 (0.757 to 0.838) | 0.39 | 0.89 | 100% |
| P3: rewrite: local facts | 0.710 (0.655 to 0.767) | 0.02 | 0.58 | 99% |
| P4: decompose: expert plans, local reads | 0.527 (0.468 to 0.583) | 0.01 | 0.44 | 94% |
| P5: cut, escalate on disagreement | 0.795 (0.752 to 0.838) | 0.59 | 0.94 | 100% |
| LADDER: ladder: decompose, cut, whole | 0.765 (0.720 to 0.805) | 0.38 | 0.77 | 100% |

Ladder ended at decompose 48%, cut 24%, whole 28%.

## T1, expert qwen2.5-32b-awq

| Policy | Accuracy (95% CI) | Words sent | Evidence sent | Parsed |
|---|---|---:|---:|---:|
| P0: local only | 0.620 (0.552 to 0.685) | 0.00 | 0.00 | 100% |
| P1: expert, whole documents | 0.845 (0.807 to 0.882) | 1.00 | 1.00 | 100% |
| P2: expert, BM25 cut (30%) | 0.825 (0.787 to 0.860) | 0.39 | 0.89 | 100% |
| P3: rewrite: local facts | 0.703 (0.647 to 0.757) | 0.02 | 0.58 | 100% |
| P4: decompose: expert plans, local reads | 0.515 (0.475 to 0.552) | 0.01 | 0.37 | 98% |
| P5: cut, escalate on disagreement | 0.838 (0.797 to 0.875) | 0.59 | 0.94 | 100% |
| LADDER: ladder: decompose, cut, whole | 0.812 (0.772 to 0.855) | 0.38 | 0.75 | 100% |

Ladder ended at decompose 46%, cut 26%, whole 28%.

## T3, expert qwen2.5-7b

| Policy | Accuracy (95% CI) | Words sent | Evidence sent | Parsed |
|---|---|---:|---:|---:|
| P0: local only | 0.335 (0.278 to 0.390) | 0.00 |  | 99% |
| P1: expert, whole documents | 0.667 (0.623 to 0.715) | 1.00 |  | 100% |
| P2: expert, BM25 cut (30%) | 0.695 (0.645 to 0.745) | 0.40 |  | 100% |
| P3: rewrite: local facts | 0.618 (0.570 to 0.660) | 0.01 |  | 100% |
| P4: decompose: expert plans, local reads | 0.907 (0.870 to 0.940) | 0.00 |  | 100% |
| P5: cut, escalate on disagreement | 0.670 (0.632 to 0.710) | 0.76 |  | 100% |
| LADDER: ladder: decompose, cut, whole | 0.685 (0.645 to 0.728) | 0.61 |  | 100% |

Ladder ended at decompose 32%, cut 12%, whole 56%.

## T3, expert qwen2.5-14b-awq

| Policy | Accuracy (95% CI) | Words sent | Evidence sent | Parsed |
|---|---|---:|---:|---:|
| P0: local only | 0.335 (0.278 to 0.390) | 0.00 |  | 99% |
| P1: expert, whole documents | 0.782 (0.733 to 0.830) | 1.00 |  | 100% |
| P2: expert, BM25 cut (30%) | 0.815 (0.765 to 0.860) | 0.40 |  | 100% |
| P3: rewrite: local facts | 0.735 (0.703 to 0.772) | 0.01 |  | 100% |
| P4: decompose: expert plans, local reads | 0.902 (0.877 to 0.927) | 0.00 |  | 100% |
| P5: cut, escalate on disagreement | 0.772 (0.730 to 0.815) | 0.79 |  | 100% |
| LADDER: ladder: decompose, cut, whole | 0.787 (0.743 to 0.833) | 0.65 |  | 100% |

Ladder ended at decompose 30%, cut 8%, whole 61%.

## T3, expert qwen2.5-32b-awq

| Policy | Accuracy (95% CI) | Words sent | Evidence sent | Parsed |
|---|---|---:|---:|---:|
| P0: local only | 0.335 (0.278 to 0.390) | 0.00 |  | 99% |
| P1: expert, whole documents | 0.970 (0.948 to 0.988) | 1.00 |  | 100% |
| P2: expert, BM25 cut (30%) | 0.958 (0.932 to 0.980) | 0.40 |  | 100% |
| P3: rewrite: local facts | 0.720 (0.682 to 0.760) | 0.01 |  | 100% |
| P4: decompose: expert plans, local reads | 0.920 (0.895 to 0.943) | 0.00 |  | 100% |
| P5: cut, escalate on disagreement | 0.963 (0.940 to 0.980) | 0.81 |  | 100% |
| LADDER: ladder: decompose, cut, whole | 0.940 (0.915 to 0.963) | 0.67 |  | 100% |

Ladder ended at decompose 32%, cut 2%, whole 66%.

## Hypotheses (T1)

H1, headroom: qwen2.5-32b-awq with the whole documents minus the local model alone: +0.225 (+0.163 to +0.292).

| Expert | H2 ladder vs whole documents (accuracy, share) | H3 ladder vs decompose | H4 ladder vs cut-and-escalate (accuracy, share) |
|---|---|---|---|
| qwen2.5-7b | −0.018 (−0.043 to +0.005), 0.36: **NOT SHOWN** | +0.237 (+0.200 to +0.275): **BETTER** | −0.020 (−0.035 to −0.003), −0.217 (−0.244 to −0.190): **NOT SHOWN** |
| qwen2.5-14b-awq | −0.018 (−0.040 to +0.007), 0.38: **NOT SHOWN** | +0.237 (+0.198 to +0.278): **BETTER** | −0.030 (−0.050 to −0.013), −0.211 (−0.246 to −0.180): **NOT SHOWN** |
| qwen2.5-32b-awq | −0.033 (−0.062 to −0.005), 0.38: **NOT SHOWN** | +0.297 (+0.258 to +0.340): **BETTER** | −0.025 (−0.050 to −0.003), −0.210 (−0.241 to −0.182): **NOT SHOWN** |

## Change per doubling of expert size (T1)

| Policy | Words sent | Accuracy |
|---|---|---|
| P1 | +0.000 (+0.000 to +0.000) | +0.049 (+0.032 to +0.067) |
| P2 | −0.000 (−0.000 to +0.000) | +0.036 (+0.022 to +0.051) |
| P3 | +0.000 (−0.000 to +0.000) | +0.006 (−0.007 to +0.020) |
| P4 | +0.000 (+0.000 to +0.001) | +0.014 (−0.004 to +0.031) |
| LADDER | +0.009 (−0.002 to +0.021) | +0.042 (+0.027 to +0.057) |
