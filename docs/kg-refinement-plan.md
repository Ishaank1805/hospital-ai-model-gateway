# Independent refinement after the first held-out failure

Written 2026-11-10 after reading the complete first 800-patient test report, before generating any outputs on these refinement sets. This is a new experiment. The original frozen method, its negative quality result, shift run and exploratory question-only control remain intact.

## Why another experiment is needed

The first method removes 36.8% of context and substantially improves on adapted legacy, but its full-note F1 difference is -0.02122175, 95% CI [-0.03096831, -0.01128973]. It does not pass the predeclared -0.02 non-inferiority target. The graph contribution is not established: KG minus no graph is -0.0004455, CI [-0.00242301, 0.00162301]. These results cannot be rewritten as success or used to choose a revised method on the same test patients.

The next candidates preserve the concept-graph approach. They test more conservative and question-dependent budgets, and grouping local anaphoric/temporal continuations with their source sentences. No trained sentence selector is added, and no ground-truth task label or answer is an input to selection.

## Fresh data, fixed before inference

Use the 2,320 patients in Ishaan's pinned menu calibration cohort that were not among our original 80 development patients. Within each of the four question types, sort SHA256(`20261110-kg-refine:` + patient ID). The first 100 are development, all remaining 480 are confirmation.

- Development: 400 patients, 100 per type.
- Confirmation: all remaining 1,920 patients, 480 per type.
- Neither set overlaps our original 80 development, 800 test or 600 shift patients. No note-content or answer filtering is used. The new confirmation set is not inspected to select a policy.

These are unused patients for this method, not a new hospital or external dataset. They come from the same Asclepius dataset and ID band as the earlier menu cohorts. Exact rows, hashes, selection rule and counts are pinned in `data/kg_refine.lock.json`.

## Fixed candidate menu

Keep Qwen2.5-1.5B, the improved extraction prompt, pinned model revisions, SapBERT pooled embeddings, seed thresholds, graph weights, relation allowlist, lexical/direct scores and whole-source-span fidelity. Pure broad requests with detected headings remain category-exclusive. No original test or shift predictions are changed.

Compare six candidates on the 400 development patients:

1. `uniform65`: the first study's 0.65 budget, as the control.
2. `uniform70`: a 0.70 budget.
3. `intent85`: terminology 0.35, broad diagnostic/causal/relation reasoning 0.85, other questions 0.65.
4. `intent90`: terminology 0.35, broad reasoning 0.90, other questions 0.60.
5. `blocks70`: uniform 0.70 with continuation blocks.
6. `intent90_blocks`: the `intent90` budgets with continuation blocks.

Intent is determined from English question text only, not the dataset task: terminology cues include stand(s) for, abbreviation, acronym, expand and meaning of. Broad-context cues include diagnosis/diagnosed, cause/causal, underlying, relationship/relation, reason, explain, why, most likely, primary/main condition, summarize/summary/overview. Terminology takes precedence when both cue sets occur. These are transparent heuristics and may fail on paraphrases; do not describe them as a calibrated clinical classifier.

Continuation blocks keep an anchor with its preceding sentence when it starts with an anaphoric or temporal connector, and with its following sentence when that sentence starts with such a connector. Cues include he/she/it/this/that/these/those/they/his/her/its/their, subsequently/later/then/afterwards/following this, and explicit day/date continuations. Greedy ranking uses the existing anchor score. A block is retained whole or skipped, never truncated; the top block may overflow and is flagged. Original order is restored. This addresses orphaned references without generating a summary.

## Selection and independent confirmation

Same Qwen2.5-3B reader, fixed prompts, FP16/SDPA, greedy, maximum 100 new tokens, batch eight, on Ada RTX 2080 Ti. Record all candidate outputs, failures and confidence intervals.

Select only among development candidates whose paired 95% lower confidence bound for F1 minus full notes exceeds -0.02 and whose mean context reduction is at least 30%. This is a selection rule, not a statistical certificate after searching candidates. Choose the least mean context share; tie-break by higher mean F1, then policy name. If none qualifies, do not touch confirmation: refine using development only and document any additional candidate before running it.

After freezing the selected policy, evaluate **all 1,920 confirmation patients**. Controls: full note, saved PubMedBERT 0.5 contexts, previous `uniform65`, chosen policy, chosen policy without the graph term, and random/lead contexts matched to the chosen token count. If chosen equals `uniform65`, avoid duplicate generations but retain condition identities. The original adapted-legacy comparisons remain in the complete first study; do not mix predictions across cohorts or software stacks.

Primary success remains lower paired 95% F1-difference bound above -0.02 and at least 30% mean context reduction, using 2,000 question-type-stratified patient bootstrap resamples, seed 20261110. Report per-type results, severe degradation, source fidelity, broad-category behavior and graph contribution. No optional stopping or confirmation-based retuning. The final report must include both the first failed study and the independent refinement, even if the new method also fails.

## Development amendment 2: reduce repeated evidence, preserve the gate

The six-policy run completed all 400 development patients and selected nothing. Its best F1 was `uniform70`: loss 0.01381825, 95% CI [-0.02726221, -0.00016504], with 31.7% reduction. The lower confidence bound does not meet the target. Intent budgets and continuation blocks did not solve the joint quality/reduction problem. Keep this failed run and its source snapshot under `reports/kg/20261110-kg-refine-v1`. Confirmation remains untouched.

Before any new variant predictions, add three fixed 0.70-budget policies, alongside the existing `uniform70` control:

- `diverse70`: greedy marginal score is existing KG relevance minus 0.25 times maximum content-word Jaccard similarity to already selected sentences.
- `coverage70`: add a 0.25 bonus for previously uncovered question words, weighted by inverse frequency within this note. No task labels or answers enter this term.
- `coverage70_blocks`: the same coverage/diversity ranking with the existing whole continuation blocks.

The repetition penalty is zero when numbers, explicit polarity, laterality or listed temporal/change qualifiers differ. It is a soft ranking penalty, never hard deletion or merging of observations, and is not a guarantee of clinical equivalence. Original spans remain intact. These variants address spending the budget on repeated discharge-summary information and missing another facet of a multi-part question; their benefit must be measured, not assumed.

Evaluate this four-policy menu plus full/PubMedBERT on the **same 400 development patients**, in a new output directory. Reuse the unchanged extraction/features byte-for-byte. Reuse an existing prediction only when patient, exact formatted prompt and reference text match, with the same pinned model/runtime and generation settings. Record every cache source; do not count reused patients as new evidence. Reject source-context or reader-stack mismatches. This avoids rerunning identical controls or benefiting from a changed full-note sample.

The confidence-bound quality gate, 30% reduction target, tie-breaks and all 1,920 confirmation patients are unchanged. If no candidate qualifies, confirmation still remains closed. Per-run candidate definitions live in the manifest so the original six-policy run remains auditable after adding variants. This is development iteration, not a new independent test or a change to the final success rule.

## Explicit promotion-rule amendment before confirmation

The second development run also qualified nothing under the original confidence-bound gate. Its strongest mean result was `coverage70_blocks`: F1 0.4887105 versus full 0.50108325, mean loss 0.01237275, CI [-0.02511408, -0.00013913], reduction 31.649%. `uniform70` was close at F1 0.487265 and 31.727% reduction. The soft-diversity variants without blocks were worse. Preserve all these failures; none is a demonstrated development non-inferiority success.

Continuing to search on the same 400 patients merely to cross a confidence bound risks development overfitting. The original development promotion rule is therefore explicitly amended, **not retroactively passed**: nominate the highest mean-F1 policy among the evaluated menu whose mean loss is at most 0.02 and mean reduction at least 30%; tie-break by smaller share then name. Label it an **unqualified candidate requiring independent confirmation**. The existing `freeze` command/gate and its `selection-failed.json` artifacts remain unchanged. A separate `nominate` command creates the new run's frozen settings with `development_confidence_gate_passed: false` and the source/result hashes.

This selects `coverage70_blocks`, and does not establish preservation. This amendment is made before any feature, context or answer generation on the locked 1,920 confirmation patients. Confirmation is now the decisive test of uncertainty: run all patients once with the seven already specified controls. The **final** lower paired 95% F1-difference bound must still exceed -0.02 and mean reduction must still be at least 30%. No final threshold is relaxed, no patient is removed, no optional stopping is allowed, and confirmation cannot be used to change the policy. A failed confirmation must be reported as failure, not repaired by testing another policy on the same cohort.

The final report must prominently distinguish this post-development promotion amendment from the original protocol and must not call the development gate passed. The separate confirmation run retains the first and second development failures and their source snapshots.
