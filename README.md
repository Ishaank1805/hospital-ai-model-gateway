# Hospital AI model gateway (v2)

A fresh start. Earlier work lives on the old branches (`ishaan`, `anivarth*`, `vikesh/exp/*`); none of it is
deleted. `PROJECT_MAP.md` (and `PROJECT_MAP.html`, the same audit as a web page) records what each branch did,
which results hold, and which claims the files don't support.

## What carries over

Only findings, not code. Code from the old branches is brought in when a new experiment needs it, with the
source commit noted. The findings that hold:

1. A learned evidence selector cuts about 65–70% of a note with little change in downstream QA (Qwen2.5-3B).
2. Presidio with clinical patterns has the highest redaction recall on our synthetic notes; pyDeid is the most
   precise.
3. Laya fine-tuned for redaction doesn't transfer to LLM-written notes.
4. Textbook RAG doesn't help small local readers; Laya reranking makes it worse.

## Ground rules for this branch

- Every number in a report or slide comes from a results file committed alongside it.
- No metric that can't fail: the leak check must not share the redactor's dictionary, and a gold set must not be
  scored against itself.
- Report paired confidence intervals; fix the decision rule before looking at results.
- Results files are never overwritten; a rerun writes a new file.
- No hard-coded personal paths; models and data are pinned by revision and hash.

## Experiments on this branch

### Kev specialist-routing pilot (2026-10-29)

Can zero-shot Kev-9B, given a card for each model, route medical questions to the model that will get them right?
Pre-registered in `docs/pilot_prereg.md`; plan in `SYSTEM.md` 6.4; write-up in `reports/specialist_routing_pilot.md`;
code in `scripts/pilot_*`.

- MediPhi pool (five experts plus merged MediPhi-Instruct, all 7,663 MIRAGE questions): Kev routing scored 0.543 on
  the 5,314 test questions against 0.576 for always using the merged model, −3.3 points (95% CI −4.4 to −2.2).
  Verdict: routing hurts. Kev's per-question ranking of the models was at chance (AUC 0.506), and it followed the
  card wording (MedWiki got 55% of picks) over the card scores.
- LLMRouterBench MedQA (20 general 7–9B models): Kev picked the best single model 98% of the time, gain 0.000.

The raw answers, cards and Kev outputs (`~/stage/pilot`, `~/stage/lrb/pilot` in the report) are no longer on the
laptop or the GPU hosts as of 2026-11-04, so the numbers above can't be recomputed from this branch.

Also here: the literature notes (`docs/literature/`), the system design (`SYSTEM.md`, `docs/pipeline.svg`) and the
2026-10-29 slides (`docs/presentations/2026-10-29/`).

### Disclosure-menu evaluation (2026-11-09)

Pre-registered disclosure menu evaluation across models and record cuts (`docs/prereg_menu.md`). Completed run directory: `reports/menu/20261108T112528Z-e7453cc-full`.

- **Scope**: 3,800 patients across 4 question types (`patient_fact`, `timeline`, `relation`, `terminology`), evaluated with all 9 readers (Qwen 2.5 0.5B to 32B-AWQ; Llama 3 1B, 3B, 8B).
- **Step 2 Crossover**: Capability × grounding coefficient $+0.0074$ ($95\%$ CI $+0.0006$ to $+0.0142$, POSITIVE) on primary Qwen family; $-0.0181$ ($95\%$ CI $-0.0313$ to $-0.0050$, NEGATIVE) on replication Llama family, indicating the crossover effect is not uniform across architectures.
- **Step 3 Menu Certification**: Menu certified against reference `qwen2.5-32b-awq`. All question types certified with quality non-inferiority.
- **Step 4 Shift Validation**: Validated on shifted patient cohort (`validation.md`).
- **Reports & Artifacts**: Detailed logs in `reports/menu/AUTONOMOUS_LOG.md` and complete audit in `reports/menu/AUTONOMOUS_REPORT.md`.

### Delegation study (2026-11-12)

Pre-registered delegation study (`docs/prereg_delegation.md`) evaluating delegation policies between a local model and remote models. Run logs in `reports/delegation/AUTONOMOUS_LOG.md`.

Earlier RAG experiments are on `vikesh/exp/laya-rag-utility` and `vikesh/exp/rag-reader-fix`.
