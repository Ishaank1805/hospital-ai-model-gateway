# Minimisation protects facts, not identities (Anivarth, Nov 2026)

Paper draft: `paper.tex` — *Escalate Evidence, Not Charts: Privacy-Minimal Edge–Cloud Routing for Clinical QA*.
Edge = Qwen3.5-2B, cloud = Qwen3.5-9B, all runs on Ada (4x 2080 Ti / 1080 Ti), models staged /share1 -> node /scratch.

## Story (current, see paper.tex)
Payload minimisation protects facts (collateral inference) but not identity: any ~1k chars of a record, and on
chief-complaint questions the questions alone, re-identify the patient; LLM re-id audits are length-confounded.

## Earlier story
1. Escalating more chart on disagreement is not where patients leak: the short excerpt sent with *every* question is.
2. Sending the cloud on-site *evidence* (question-matched record lines, dataset-agnostic lookup) instead of chart
   excerpts is more accurate and leaks far less on structured records (Synthetic Hospital), and exposes a measurable
   privacy–utility frontier on narrative records (LongHealth).

## Headline numbers (patient-clustered 95% CIs, vs current fallback design)
| | Synthetic Hospital acc | LongHealth acc | SH longitudinal attack (chance 20%) |
|---|---|---|---|
| Current design (compact + long excerpt on disagreement) | 64.6 | 59.5 | 82.9 |
| Lookup-only, 800 chars | 79.3 (+14.7 [10.9, 18.5]) | 54.5 (−5.0 [−10.2, 0.3]) | 61.9 (−21.0 [−23.4, −18.8]) |
| Lookup-only, 400 chars | 74.5 | 51.2 | 52.9 |

## Run → script → log (`run-logs/<run>.jsonl` holds the run's JSON result lines)
| Run | Script | What |
|---|---|---|
| 948e77d2 | edge_encounter.py | 2B locates encounter (pilot, 52 disagreements) |
| 27a2fe78 | edge_onset.py | problem-list onset locator (pilot) |
| 1f8777df | onset_exact.py | exact complaint matching (pilot) |
| 2c38a7e5 | sh_onset_scale.py | onset rule on 817 held-out items (CPU) |
| 2c0513e5 | sh_onset_synonyms.py | SNOMED/ICD synonym expansion (CPU) |
| 37319c69 | sh_end2end.py | held-out end-to-end, 817 items |
| 03548404 | sh_lookup_evidence.py | lookup evidence given to 2B / 9B |
| a7f69dfe | ga_eval.py + generic_lookup.py | dataset-agnostic lookup, SH + LongHealth |
| b127bf40 | ga_guided.py | 2B-guided lookup (term expansion, reranking) |
| 8f5c4bb9 | priv_attack.py | longitudinal attack across policies |
| 0fe4c89d | lookup_only.py | lookup-only requests: utility + attack |
| 212fed7d | hybrid_escalate.py | hybrid: lookup first, excerpt on disagreement |
| 6c304ce2 | budget_sweep.py | lookup budget frontier 200-1600 + leave-one-out attack |
| 80ce80da | vk/round21_22_23_24.py | round 21: evidence escalation inside Vikesh's gateway (accuracy + registry re-id) |
| b0f4d0a4 | vk/round21_22_23_24.py | round 22: length-matched random-line control |
| 3ce2468a | vk/round21_22_23_24.py | rounds 23-24: generaliser fix; chunked attacker |
| 3657824a | r26.py | round 26: string attackers on rounds 21-25 payloads (CPU) |
| 81086969 | r25.py | round 25: short + generalised lookup in weak-reader gateway (utility, collateral, re-id) |

Rounds 21-24 run inside Vikesh's gateway code (branch vikesh/exp/round-17-...), copied under vk/ in the orx repo.
