# Per-patient privacy, audit reliability and generalised evidence

Code for the paper *Send Generalised Evidence, Not Records* (`papers/generalised-evidence`) and the per-patient
evaluation of *Small Requests, Large Disclosures* (`papers/patient-level-privacy`).

```
disclosure_pilot/   experiment scripts (one file per experiment; run from this folder)
vk/                 the accurate gateway (Kansal et al.) the rounds 21–24 experiments run inside
run-logs/           the JSON result lines of every run, named by run ID
saved-outputs/      model outputs that later experiments read, named by run ID
results/            aggregate results of the per-patient study
```

Run `bash scripts/setup_paths.sh` from the repository root first; it links the data and `saved-outputs/` to the
paths the scripts read.

## Run → script → result

| Run | Script | What it measures | Paper / slides |
|---|---|---|---|
| 948e77d2 | `edge_encounter.py` | 2B locates the diagnosing encounter (pilot) | development |
| 27a2fe78 | `edge_onset.py` | problem-list onset locator (pilot) | development |
| 1f8777df | `onset_exact.py` | exact complaint matching (pilot) | development |
| 2c38a7e5 | `sh_onset_scale.py` | onset rule on 817 held-out items (CPU) | development |
| 2c0513e5 | `sh_onset_synonyms.py` | synonym expansion (CPU) | development |
| 37319c69 | `sh_end2end.py` | held-out end to end, 817 items | weak-reader baseline |
| 03548404 | `sh_lookup_evidence.py` | lookup evidence given to 2B and 9B | development |
| a7f69dfe | `ga_eval.py` + `generic_lookup.py` | dataset-agnostic lookup on Synthetic Hospital and LongHealth | the fix |
| b127bf40 | `ga_guided.py` | 2B-guided lookup | development |
| 8f5c4bb9 | `priv_attack.py` | collateral inference across policies | frontier figure (a) |
| 0fe4c89d | `lookup_only.py` | lookup-only requests: utility and attack | frontier |
| 212fed7d | `hybrid_escalate.py` | lookup first, excerpt on disagreement | frontier |
| 6c304ce2 | `budget_sweep.py` | lookup budget 200–1,600 characters | frontier table |
| 80ce80da | `vk/scripts/round21.py` | round 21: evidence escalation inside the accurate gateway | what leaks |
| b0f4d0a4 | `vk/scripts/round21.py` | round 22: length-matched random-line control | what leaks |
| 3ce2468a | `vk/scripts/round21.py` | rounds 23–24: generalisation; chunked attacker | the fix, audit |
| 81086969 | `r25.py` | short generalised evidence in the weak-reader gateway | the fix (main table) |
| 3657824a | `r26.py` | name-matching attackers on all round 21–25 payloads (CPU) | audit table |
| db38db8b | `r27.py` | MediPhi attacker on the same payloads | audit table |

`run-logs/<run>.jsonl` holds each run's JSON result lines; `run-logs/r27-mediphi-db38db8b.log` is the full log of
round 27.
