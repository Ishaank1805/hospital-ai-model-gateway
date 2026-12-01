# Paired Laya comparison
Patients: 300

| Metric | Base | Fine-tuned | Difference |
|---|---:|---:|---:|
| precision | 0.41551 | 0.56011 | +0.14460 |
| recall | 0.67251 | 0.77152 | +0.09901 |
| f1 | 0.48700 | 0.60510 | +0.11810 |
| char_reduction_pct | 64.68985 | 67.88603 | +3.19618 |
| token_reduction_pct | 64.23395 | 67.76312 | +3.52917 |
| latency_ms | 959.78816 | 942.02265 | -17.76552 |
| empty | 0.00000 | 0.01000 | +0.01000 |
| budget_exceeded | 0.00000 | 0.00000 | +0.00000 |
| patients | 300.00000 | 300.00000 | +0.00000 |

Silver PHI labels do not support exhaustive precision/F1. Evidence overlap and lexical clinical-fact metrics do not establish clinical safety.
