# Pre-push review

**What this change does:** The backend selects source EMR text using clinical mention candidates, ontology matching and query-scope rules. The recorded experiment measures downstream QA loss and context reduction on a locked synthetic-note cohort. This review prepares the code, evidence and documentation for the user's approval; it does not authorize a push.

## Review coverage

| Reviewer | Scope | Outcome |
|---|---|---|
| Statistics subagent | Sampling, frozen protocol, cached development predictions, complete outputs, bootstrap, claims | No numerical or sampling bug found that invalidates the aggregate result; reporting/integrity findings below. |
| Backend subagent | Input adapters, mentions, artifact loading, GPU guards, selection and tests | Found an unchecked-pickle path and several safety/annotation/documentation gaps; fixes below. |
| Delivery subagent | Documentation and publication package | Did not complete because the provider usage limit was reached. No successful third independent review is claimed. |
| Parent agent | Formatting, reproduction, publication contents and fixes | Completed delivery checks and regression verification. This is not an additional independent subagent review. |

The review target is the legacy-derived backend and its experiments, not the frontend or every unrelated gateway experiment. Expected load is a single-user research CLI/batch workflow, not a public concurrent service. The original evaluated report/code is retained in the private local archive; publication-normalized source snapshots remain under the run's `source/` directory.

## Must fix — resolved

1. **Some entry points could load arbitrary pickles.** `ConceptIndex` in `kg_selector/runtime.py` trusted caller-side checks, but the older CLI and scripts did not all perform them. A mismatched or malicious artifact path could reach `pickle.load`. The constructor now checks both pickle digests against the project manifest before imports, GPU access or deserialization. A regression test proves a rejected file reaches neither GPU setup nor pickle loading.

2. **The report digest became stale after formatting.** `completion-check.json` recorded the original report digest. It now explicitly identifies that digest as the report at `f4893bb`; it does not pretend to describe the current formatted report. `review-release-check.json` records the reviewed report's current digest. Numerical results and the original digest are preserved.

## Should fix — resolved

3. **Direct Python calls could bypass the GPU-family policy.** The old `check_gpu()` allowed other CUDA GPUs and checked CUDA before SLURM. It now requires SLURM first and accepts only RTX 2080 Ti. CPU tests use fake CUDA objects; no laptop GPU is probed.

4. **Contracted negation dropped action annotations.** `Aspirin wasn't stopped` produced no action candidate, while `was not stopped` worked. Auxiliary matching now expands contracted negation for interpretation without changing source offsets. Tests cover straight/curly apostrophes and `Don't stop aspirin`. The rule remains conservative and is not a complete medication-event parser.

5. **Generic date attributes were omitted.** Structured `start`, `end` and `stop` keys were absent from the projection whitelist. They are now retained in text and raw selected-record attributes, with tests for a symptom end date and medication stop date. These new structured-input cases were not part of the prose benchmark.

6. **Whitespace preservation was overstated.** The specific-abbreviation branch intentionally uses the legacy newline join. The report now distinguishes that branch from the standard path's whitespace-preserving interval merge. The frozen selector was not changed to improve a held-out result.

7. **The audit wording implied more independence than it established.** Remote and local passes are separate-process reproducibility checks using the same scoring/bootstrap helper. This limitation is now explicit. They do not independently validate a shared implementation bug.

8. **The lexical control description was incomplete.** The report now identifies the scope/fallback, adjacency, lexical coverage, repetition and applicable literal/section terms it retains. “CUI-free” does not mean a bare keyword-only scorer, and statistical similarity is not proof of equivalence.

9. **CLI provenance and node documentation were incomplete.** CLI hashes now include its model/artifact manifests and connected implementation files. The guide distinguishes historical `gnode074` jobs from current mention jobs on `gnode070`.

10. **Local model/environment directories could be staged accidentally.** `.venv-mentions/`, `artifacts/` and `hf-cache/` are now ignored. Dataset attribution and upstream terms are documented in `data/README.md`.

## Retained limitations

- No new full GPU inference or final-run batch/order sensitivity experiment was run during this review. The published result is for its recorded order, batch size and frozen code. The earlier repeatability experiment is not a substitute for a repeat of this confirmation cohort.
- Development cache signatures do not identify the complete CUDA/driver environment. The actual study's package and hardware records are retained; stronger future cache-environment pinning remains work.
- Negative-infinity logits can represent intentional vocabulary masking. The suggestion to reject every negative infinity was not adopted; no evidence showed it invalidated this run.
- Medication-action rules cover limited auxiliary patterns. Dose-bearing gaps and complex coordination remain unresolved rather than being assigned a guessed current-medication state.
- Peak memory, persistent-service throughput, clinical validity, non-English inputs and clinician-adjudicated completeness were not established.
- Aggregate qualification is narrow. Patient-fact preservation fails the stated margin, and no clear advantage over the simpler CUI-free comparator was established.

## Validation after fixes

- **102 CPU regression tests passed**, with eight upstream dependency warnings. The test log is retained alongside this review.
- **6,000 cached-feature contexts** from the selected, no-graph and CUI-free conditions exactly match the frozen saved text and offsets. This checks selection compatibility, not fresh model inference; see `context-parity.json` and its reproduction script.
- Selection/scoring files and reader/encoder computation functions match the evaluated versions. Reviewed changes strengthen loading/hardware preconditions, improve annotations and preserve extra structured fields. The original frozen manifests, model outputs, summaries and audits were not refrozen or relabelled.
- Largest tracked file at inspection: **27.76 MiB**. No tracked pickle files, model weights, Python environments or Hugging Face cache were found. A limited credential-pattern scan found no candidates; it is not a comprehensive secret-history audit.
- Source cards were checked for attribution: Asclepius declares CC BY-NC-SA 4.0; MedMentions declares CC0. The notice does not grant a blanket code license or redistribution rights to excluded ontology/model artifacts. No comprehensive legal review was performed.

## Approval boundary

The proposed destination is `origin` (`Ishaank1805/hospital-ai-model-gateway`), branch `vikesh/exp/kg-emr-selection`. Only local preparation/commits are authorized now. Push and PR creation have not been performed. Local untracked intermediate logs are excluded from the push candidate.

**Verdict: Ship this bounded research package after user approval.** This is not a clinical-deployment approval or a claim of superiority over Ishaan's selector.

**Not checked:** a fresh end-to-end GPU run of the post-review code, final-run batch sensitivity, public-service load or clinical correctness. The narrower cached-feature compatibility proof and CPU regression coverage are documented above.
