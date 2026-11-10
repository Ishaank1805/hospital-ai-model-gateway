# Knowledge-graph EMR selection evaluation

Written 2026-11-10 before GPU inference or evaluation of this method. This is a distinct, answer-free concept-graph method, not a retraining of PubMedBERT/Laya. The app, dialogue summarization, model routing, redaction and cloud APIs are out of scope.

## Provenance and comparable data

Fetched `origin/ishaan-exp/menu` at `12c11da9b9164e9f03c99414c3135b0f1e4192d5`. Reviewed its preregistration, data manifest, selection/reader/scoring code and run manifest. Latest cohorts are synthetic Asclepius notes, not the old structured patient101/patient102 files. The pinned menu sets contain 2,400 calibration, 800 test and 600 shifted patients. Four equally represented tasks: patient facts, timelines, relations, terminology. These patients exclude prior selector training/fresh/wide sets. This method needs no selector training labels. Source files and hashes are in `ported/ishaan_12c11da/provenance.json`.

Use the 20 lowest SHA256(patient ID) patients per question type from calibration for development, 80 total. Selection is independent of notes and answers. Test and shift stay untouched until settings are frozen. Test is 800 patients; shift is 600. No test/shift tuning. Development is small and cannot certify clinical safety. If development cannot identify an acceptable setting, report failure, retain the conservative setting, and do not tune on held-out data.

## Improvements and controls

- Preserve original note spans and ordering. No generated summary; never truncate a retained sentence. Structured EMRs are projected into typed sections with values/dates before selection.
- Greedy, revision-pinned Qwen2.5 and Qwen3.5 extraction. Qwen3.5 thinking disabled. Validate JSON field types, strip whitespace, deduplicate, record malformed/truncated output, retain valid empty arrays. Terms are retrieval targets, never assertions of patient diagnoses.
- SapBERT/FAISS concept mapping; diagnostically filtered two-hop SNOMED graph. Improved traversal caps 32 neighbors per source, sorts deterministically, discounts each hop by 0.65, propagates seed confidence.
- Sentence score = 0.50 direct SapBERT cosine + 0.25 within-record IDF query coverage + 0.25 best confidence-weighted graph match. Direct semantic and lexical anchors avoid graph hubs dominating relevance. This remains an unsupervised concept method, not a learned question-sentence selector.
- Whole-sentence budget with score threshold 0.65 times best score. Always keep at least the best sentence, explicitly flag budget overflow. Source offsets retained.
- Broad category matches use explicit note headings; do not claim structured category recall on unstructured prose. Both adapted legacy and improved methods use the same heading adapter. Pure broad requests retain all detected requested-category spans, even if this exceeds the budget; overflow is reported. Mixed requests boost requested categories alongside clinical relevance. No task label or answer enters extraction/scoring.

Development candidates: original legacy two-pass prompts with Qwen2.5 and greedy decoding, improved one-pass prompts with Qwen2.5 and Qwen3.5, budget fractions 0.35, 0.50, 0.65. Compare all candidates on the 80 development patients. Choose the smallest mean token share whose mean SQuAD F1 loss versus same-reader full notes is at most 0.02; break ties by higher F1, then model name. If no candidate qualifies, freeze the highest-F1 candidate, label the target unmet, and keep its held-out results descriptive. This is model/configuration selection, not a confidence certificate. Use the selected extractor and budget unchanged on test and shift.

Final controls: full note; adapted original legacy; saved Ishaan PubMedBERT threshold 0.5 selections; frozen improved KG; same improved features with graph contribution removed; deterministic random and lead contexts matched to the KG token count. Original legacy baseline differs from web app in prose adapter and greedy decoding; label it adapted legacy, not an exact reproduction. Saved PubMedBERT contexts come from `reports/menu/20261108T112528Z-e7453cc-full` on the source commit. Regenerate every method's answers on Ada, rather than mix their workstation answers with ours. No selector checkpoint is required to replay the saved contexts, but it is required to regenerate that baseline on new notes.

Baseline-input clarification from source audit: upstream PubMedBERT selection receives `rec["task"]` and prefixes it to the question. Our KG/adaptive selectors receive no dataset task label. The replay compares context outputs under the same reader, not architectures under identical selector information. Keep this difference visible alongside the measured results.

## Reader, metrics and decision rules

Same prompt, revision-pinned Qwen2.5-3B-Instruct, greedy decoding, maximum 100 new tokens as Ishaan. FP16 on Ada RTX 2080 Ti, fixed batch size. Record actual software/hardware and inference timing; same settings for all methods. Standalone runs use only Ada allocations. Never use RTX 4090 or Blackwell. No cloud inference.

Primary: SQuAD token F1 and Qwen2.5-3B tokenizer context reduction. Secondary: Ishaan's legacy precision/recall/F1 and entity recall (lexical proxy, not clinical entity extraction), ROUGE-1/L, empty selection rate, large-degradation rate (F1 drop >0.25), extraction parse failures, whole-sentence budget overflow, total selection/reader time. Per task and aggregate. Paired stratified patient bootstrap, 2,000 resamples, seed 20261110, 95% percentile intervals. Quality target: lower CI of KG minus full F1 > -0.02; reduction target: at least 30% mean context tokens removed. Report jointly achieved only if both hold. Report KG minus no-graph difference, whether or not favorable. Counts and all failed cases stay in denominators.

Do not call reduction a privacy guarantee, lexical F1 clinical correctness, an ID-band shift a hospital-domain shift, or correlations proof of graph benefit. No clinician-checked labels exist in these cohorts. Explicit clinical safety evaluation remains separate. Upstream full-vs-cut answers use several software stacks; we do not use them as numerical controls.

## Artifacts

Append-only stage JSONL outputs; immutable run directory; manifests with source/data/model/artifact hashes. No raw artifacts or model weights committed. Copy outputs back from Ada. `RESULTS.md` must cite the actual run, completion counts, frozen choice, confidence intervals, failures, commands and limitations. Failed runs remain recorded, not silently replaced.

## Numerical smoke correction, before any downstream QA

The first FP16/eager extraction attempt produced invalid repeated `!` outputs, rather than usable JSON. It is preserved under `reports/kg/20261110-kg-v1`, marked invalid. The runtime switches to SDPA and checks every generation step for NaN/positive-infinity logits before argmax. Real-model smoke checks must pass before restarting calibration in a new run. No downstream scores or held-out outputs informed this correction.

The first reader smoke at job 66975 returned an incorrect metformin dose with an ad-hoc user-only prompt. That is preserved as a reader error, not silently discarded. The next smoke uses the actual fixed benchmark system/user prompts and distinguishes runtime validity from dose correctness. The reader is retained for comparability; its clinical correctness is evaluated, not assumed.

## Development revision 2, before held-out evaluation

Run `20261110-kg-main` completed all 80 development patients and found that no candidate met the mean-loss target. The best candidate lost 0.0421225 F1 and retained only 0.2909608 of the note despite a 0.65 budget. Its relative score cutoff of 0.65 was still binding. The policy is rejected; its source snapshot, outputs and failed frozen choice remain unchanged.

The next development run removes the extra relative-score cutoff, retaining score order and whole-sentence token budgets. It repeats exactly the six original model/budget candidates on the same 80 development patients, with the same reader, baseline prompts, metrics and decision rule. Extractions and feature scores are reused byte-for-byte, with their source run and hashes recorded; answers are regenerated. No held-out patient is used to make this change. The selected policy will be frozen only after this development pass. The initial cutoff description above refers to the rejected pass; the final candidate cutoff is 0.0.

## Descriptive checks fixed before held-out inference

After both held-out sets finish, repeat the full-note and frozen-KG answers for 32 test patients, the eight lowest SHA256(patient ID) per question type. Same model, stack and batch size, different batch composition. Report exact agreement and mean SQuAD F1 between old and new outputs, without using reference answers, selecting a method, or changing any prediction. This diagnoses reproducibility, not correctness. Also run both real-model CLI input paths on the synthetic fixtures under `tests/fixtures`, checking original-span fidelity and medication/cessation text retention. These fixtures are smoke checks, not added evaluation patients.

Timing is reported with its actual scope: extraction-call time, feature-building time and reader-generation time are amortized over their recorded batches and exclude initialization and serialization. Budget assembly is not instrumented separately in the primary run. The two CLI smoke processes additionally record full wall time including initialization, with cached model files; these small fixtures are not a general latency benchmark. Replayed PubMedBERT contexts do not establish that selector's inference latency.

## Broad-request implementation correction, before held-out answers

A code audit found that mandatory requested-category spans could be followed by unrelated spans to fill the remaining budget. When the requested heading matches exist, pure broad requests now return only those spans, retaining them all even above budget. With no heading matches the existing ranked-retrieval fallback remains; category exclusivity is not guaranteed in that case. Specific/mixed requests keep the frozen ranking/budget behavior. No new parameter was selected from data.

Neither extractor produced a nonempty mandatory-category set on any of the 80 development patients, so no development candidate output or model/budget choice is affected. Both complete feature files were checked, and their hashes and the correction's source hash are recorded in `reports/kg/20261110-kg-budget/broad-policy-freeze.json`. At the correction, job 67007 was still extracting test queries and neither held-out contexts nor answers existed; this was verified remotely. The base `frozen.json` remains unchanged. Synthetic broad-category tests cover exclusion as well as retention; the real CLI fixtures assert the exact requested-category span set. The benchmark's limited pure-broad coverage must be reported rather than inferred from overall QA scores.

## Exploratory no-record control

Added while test answer generation was still in progress, before examining any complete held-out QA report. Run the same reader and fixed prompts for all 800 test and 600 shift questions with the record replaced by the existing empty-evidence placeholder. Report aggregate and per-type F1 and paired differences against the primary full-note answers. This distinguishes retained-record utility from prior medical knowledge or patient information already in the question. It is an exploratory control, not another selection candidate, and cannot change the frozen model, budget, predictions or primary success rule. It measures removal of record context, not zero patient disclosure. Its files and job are separate from the seven-method primary matrix.
