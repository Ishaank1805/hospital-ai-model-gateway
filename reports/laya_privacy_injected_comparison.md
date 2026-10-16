# Paired Laya comparison
Patients: 100

| Metric | Base | Fine-tuned | Difference |
|---|---:|---:|---:|
| recall | 0.60013 | 0.30171 | -0.29842 |
| exact_entity_recall | 0.11379 | 0.23232 | +0.11853 |
| known_identifier_residual_rate | 0.60074 | 0.76084 | +0.16010 |
| partially_unredacted_identifier_rate | 0.50574 | 0.72422 | +0.21848 |
| latency_ms | 20892.52808 | 20899.01269 | +6.48461 |
| candidate_exact_entity_recall | 0.88218 | 0.88218 | +0.00000 |

Silver PHI labels do not support exhaustive precision/F1. Evidence overlap and lexical clinical-fact metrics do not establish clinical safety.
