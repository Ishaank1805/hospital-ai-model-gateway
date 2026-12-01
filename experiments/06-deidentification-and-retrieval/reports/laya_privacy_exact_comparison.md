# Paired Laya comparison
Patients: 36

| Metric | Base | Fine-tuned | Difference |
|---|---:|---:|---:|
| precision | 0.45948 | 0.94444 | +0.48497 |
| recall | 0.94619 | 0.88807 | -0.05812 |
| f1 | 0.59276 | 0.88111 | +0.28835 |
| exact_entity_recall | 0.44352 | 0.87963 | +0.43611 |
| known_identifier_residual_rate | 0.03333 | 0.18981 | +0.15648 |
| partially_unredacted_identifier_rate | 0.03889 | 0.12037 | +0.08148 |
| clinical_text_preservation | 0.13889 | 0.94444 | +0.80556 |
| latency_ms | 1108.36186 | 1106.53188 | -1.82997 |
| candidate_exact_entity_recall | 1.00000 | 1.00000 | +0.00000 |

Silver PHI labels do not support exhaustive precision/F1. Evidence overlap and lexical clinical-fact metrics do not establish clinical safety.
