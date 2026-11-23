# Privacy-minimal edge–cloud escalation (Anivarth, Nov 2026)

Paper draft: `paper.tex` — *Escalate Evidence, Not Charts: Privacy-Minimal Edge–Cloud Routing for Clinical QA*.
Edge = Qwen3.5-2B, cloud = Qwen3.5-9B, all runs on Ada (4x 2080 Ti / 1080 Ti), models staged /share1 -> node /scratch.

## Story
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
| (running) | hybrid_escalate.py, budget_sweep.py | hybrid policy; budget frontier + leave-one-out attack |
