# Paired Laya comparison
Patients: 107

| Metric | Base | Fine-tuned | Difference |
|---|---:|---:|---:|
| precision | 0.47912 | 0.61827 | +0.13916 |
| recall | 0.65209 | 0.76139 | +0.10929 |
| f1 | 0.51350 | 0.62659 | +0.11309 |
| char_reduction_pct | 67.03110 | 67.89192 | +0.86082 |
| token_reduction_pct | 66.46774 | 67.80610 | +1.33836 |
| latency_ms | 931.72148 | 1023.31948 | +91.59800 |
| empty | 0.00000 | 0.00935 | +0.00935 |
| budget_exceeded | 0.00000 | 0.00000 | +0.00000 |
| patients | 107.00000 | 107.00000 | +0.00000 |

Silver PHI labels do not support exhaustive precision/F1. Evidence overlap and lexical clinical-fact metrics do not establish clinical safety.
