# Second external review: disclosure gateway study (commit 2384b51)

Reviewer: independent, no prior contact with the study. Written 2026-11-20. I read the report, the pre-registration,
the related-work draft, the round 12-15, linkage and Presidio results and code, and the teammate's three analyses on
`origin/ishaan-exp/session-abstention`. I wrote sections 1-7 before opening the earlier `REVIEW.md`. No LongHealth text
is quoted here. The Synthetic Hospital database is not on this machine, so I could not re-run anything that needs it;
those numbers are checked only against the committed JSON files, and I say so where it matters.

## 1. What the paper claims

1. A local-small / cloud-large clinical QA cascade evaluated per question looks frugal (26% of text per question), but
   per patient over 20 LongHealth questions it sends 100% of every record and every surname; a bounded variant passes
   50% of each record by about question 17.
2. A repaired design (known-identifier redaction, date shift, no option text in retrieval, de-identified whole-record
   fallback) passes a pre-registered confirmation on 400 new Synthetic Hospital questions: +4.0 points over the local
   2B, non-inferior to the 9B reading the original record, 74% of questions answered with no cloud call.
3. Payload cleaning does not stop re-identification by a provider holding a 1,268-patient registry: a string matcher
   links 69-88% of de-identified records, the 9B picks the right patient among ten 96% of the time, 90-92% from the
   questions and options alone. Smaller fallbacks, diagnosis masking and Presidio do not change this; withholding the
   identifying calls removes the accuracy gain.
4. Framing: the contribution is the per-patient, identifier-level evaluation, not the cascade components.

## 2. Verdict

**NOT READY.** The experiments are close, but two of the three headline findings rest on designs a careful reviewer
will take apart in one paragraph, and the paper's own "repaired design" fails its own headline metric without the
report saying so. Most of what is needed is CPU-only replay of existing answers plus one short GPU job for a harder
attack. One medium GPU job (R4) is what turns a 20-patient anecdote into a result.

| | Score (1-10) |
|---|---:|
| Workshop acceptance as the report stands | 4 |
| After R1-R3 and R5, with the cuts in section 6 | 6 |
| After R1-R5 | 7 |

My main objection is coherence, not effort. The report argues three things that pull against each other: per-question
metrics hide per-patient exposure; here is a fix that is accurate on per-question metrics; the fix does not protect
anyone. A workshop paper can carry the first and third as a measurement paper. It cannot present the second as a fix.

## 3. Correctness problems in code or numbers

What I recomputed or spot-checked matches the committed files: round-13 accuracies and H20-H22 intervals
(`round13-eval.json`); round-15 H24, H25, LLM attack top-1 (0.962 / 0.962 / 0.900 for the round-10 set over 130
patients; 0.962 / 0.962 / 0.924 for round 13 over 105) and string attack (0.468 / 0.278 / 0.184; 0.178 / 0.115 /
0.073); linkage top-1 (0.883, 0.692, 0.178, 0.468); linkage-gate rows; Presidio rates; Holm-adjusted p-values
(0.001-0.043 in `data/review-analyses.json`, consistent with Holm on the five raw values). The round-15 attack file has
705 attack answers (130×3 + 105×3), every one starting with an entry number, so parse failures are not an issue. I
found no arithmetic error. The problems are in what is measured and what is left out.

**C1. The repaired design sends the whole de-identified record for every LongHealth patient, and the report does not
say so.** I replayed the round-12 exploratory policy (local if confident or agreeing with `C-gate-red`, else
`C-whole-red`) on LongHealth order 0 from `round3/local-whole.jsonl`, `round5/conf.jsonl` and `round12/cloud.jsonl`
(script: `scripts/cascade_conf.py:rows_for` plus 15 lines; CPU). Accuracy 0.845 and escalation 25.75% reproduce the
report (`disclosure-gateway-report.md:140`). **All 20 of 20 patients get their whole de-identified record sent**; the
first whole-record call comes at question 1-13, median about 6. Round 13 has one question per patient
(`scripts/sh_items.py:89-128`), so it cannot show this, and "74% answered without any cloud call"
(`disclosure-gateway-report.md:24`) is a per-question number, the exact measure section 1 says misleads. This is the
single biggest problem in the report.

**C2. The 9B attack's candidate sets are easy, and the question names the answer.** `scripts/round15.py:46-53` draws
the nine decoys only by sex and age ±5. The questions in both sets name one of the patient's diagnoses (cc-dx in
round 13, `sh_items.py:107-109`; in the round-10 set the presence options contain the gold diagnosis plus four
diagnoses chosen to be absent from this patient, `sh_items.py:42-49`). The decoy profiles list their own diagnoses
(`round15.py:59-61`), so the attack mostly asks "which of ten random people has diagnosis X". The question-only result
(0.90-0.92) says as much. Against the full registry the string attacker gets 0.07-0.18 from the same questions
(`round15-eval.json`). The "ten look-alikes" wording (`disclosure-gateway-report.md:28`, `:174-175`) overstates the
attack; the right quantity is how many registry patients share the disclosed diagnoses.

**C3. The linkage gate is scored by the attacker it gates on.** `scripts/linkage_gate.py:31` blocks a call when
`linkage.attack` ranks the patient first with probability ≥ θ; `:50` then scores linkage with `linkage.summarise`,
which runs the same `attack`. A linkage of 1-2% after gating is therefore by construction. The 9B attacker, which
succeeds from questions alone, was not run on gated payloads. The accuracy half of the result (−7.75 and −4.0 points;
calls fall from 263 to 58 and from 143 to 51) is real; the linkage half is circular
(`disclosure-gateway-report.md:191-193`).

**C4. The "0 of 20 patients" redaction result is measured with the redactor's own forms.** `scripts/round12.py:28-30`
(`dob_forms`) and `scripts/review_analyses.py:70-76` (`birthday_forms`) enumerate the same four date formats. The
detector finds the birth date in only 65% of whole records even before redaction (`review-analyses.json`, "cloud reads
everything"), so the post-redaction zero only says that the formats the gateway knows are gone. The surname check is a
substring test on the known surname. The report half-says this for Presidio (`:197-198`) but not at `:132-133`.

**C5. Per-patient curves use one fixed question order.** `scripts/review_analyses.py:79-90` replays questions in
benchmark order; the three "document orders" change the local model's input, not the question order
(`disclosure-gateway-report.md:95-96`). The k-curve has no interval over question orders. The teammate's
session-abstention analysis already uses 50 seeded orders per patient.

**C6. "De-identified" means different things on the two datasets.** Synthetic Hospital has no patient names or birth
dates (`scripts/round13.py:5-6`), so its "de-identification" is a date shift plus provider names. H22 (de-identified
whole ≈ whole) is close to a null manipulation there and should not be read as evidence that de-identification is
free. The only dataset where redaction removes patient identifiers (LongHealth) showed a 3.25-point cost (H18 not
shown).

**C7. Minor.** Linked payloads append the whole record once per escalated question (`scripts/round15.py:76-78`,
`scripts/linkage.py:73-75`), and the LLM attacker truncates at 6,000 words (`round15.py:23, 57`). Records are about
2,000 words, so this rarely bites, but the deduplicated payload is what a provider holds. I could not check the round-15
"age and sex add nothing" ablation: it is quoted in the pre-registration but I found no committed file for it
(unverified).

## 4. Required experiments before drafting

Costs assume one Slurm job with 4× 2080 Ti and the 9B in fp16, scaled from the logged runs: round 13 (400 SH items,
3 local + 3 cloud passes) took 1 h 42 min; round 15 (330 cloud answers + 705 attack prompts) took 30 min.

**R1. Per-patient accounting of every policy in the paper, over random question orders (CPU, minutes).**
- Protects: claim 1 (the main finding) and the honesty of claim 2.
- Design: extend `review_analyses.per_patient` to (a) the round-12/13 repaired design on LongHealth order 0 (redacted
  gate cut, de-identified whole-record fallback), (b) the round-14 50% fallback, (c) the round-15 masked policy;
  replay each over 50 seeded question orders per patient; report the k-curve with patient-bootstrap intervals, median
  k to 50% and to 100%, and the share of patients who get a whole de-identified record. Count question and option text
  as before.
- Cost: CPU only, existing answers.
- What changes the paper: I already know (a) sends a whole record for 20/20 patients in the benchmark order. If that
  holds over orders, claim 2 becomes "a design that is accurate and passes per-question checks still discloses every
  de-identified record within about 6 questions", which strengthens claim 1 and must replace the current framing of
  section 5.

**R2. A hard-negative re-identification attack (GPU, about 1-1.5 h in one job).**
- Protects: claim 3 and the sentence "the question alone identifies the patient".
- Design: for each patient with a cloud call, build candidate sets of 10 and 50 registry patients matched on sex,
  age ±5 **and** sharing every diagnosis named in the question (fall back to sharing the most diagnoses where too few
  exist; report how often). Attack four payloads: unmasked, masked, question + options, question only without
  options. Run a no-model baseline on the same candidate sets (string overlap of the payload's diagnosis names with
  each profile, random tie-break) so the 9B's added value is visible. About 235 patients × 4 payloads × 2 sizes ≈
  1,900 prompts; the 50-candidate prompt is about 3k tokens of profiles.
- What changes the paper: if the question-only rate falls to near chance with hard negatives while the payloads stay
  high, the conclusion flips from "the question alone identifies the patient, so payload cleaning cannot help" to
  "payload content identifies the patient, and masking (or a better minimiser) is the lever". If all four stay high,
  claim 3 survives in a much stronger form.

**R3. Anonymity-set size and attacker-knowledge sensitivity (CPU, minutes; needs the SH database).**
- Protects: claim 3 against "a provider with a full diagnosis registry is an unrealistic attacker".
- Design: per patient, count registry entries consistent with what was sent (diagnosis names found, sex, age band):
  report median k and share with k = 1 and k ≤ 10, per call and linked across a patient's calls (this is related-work
  idea 1, never run). Repeat the string attack with weaker registries: primary diagnoses only; each comorbidity
  dropped with probability 0.5; diagnosis category instead of name.
- What changes the paper: if linkage collapses under a partial registry, claim 3 must be stated as conditional on a
  near-complete diagnosis registry, and the abstract's "payload cleaning does not prevent re-identification" softens.

**R4. A many-questions-per-patient Synthetic Hospital set under the frozen repaired policy (GPU, about 3-4 GPU-hours,
1-1.5 h wall over three jobs).**
- Protects: claim 1 beyond 20 LongHealth patients, and claim 3 as a function of questions asked.
- Design: 100 patients not in round 13, 8-10 new questions each mixing the four existing templates (presence, date,
  cc-date, cc-dx), seeded; pre-register before generation. Per item: local draft and whole-record answer with letter
  probabilities; cloud `C-gate-red`, `C-whole-red`, `C-whole`. Report accuracy, per-patient k-curve (R1 tooling),
  string and hard-negative LLM linkage (R2 tooling) after k = 1, 3, 5, 10 questions.
- What changes the paper: this is the only test of the main finding on a second dataset and on more than 20
  patients. If exposure saturates much more slowly than on LongHealth (shorter records, higher local accuracy), the
  headline must be stated as dependent on the escalation rate, with the curve as the result.

**R5. Label audit of the cc-dx and date items (CPU, minutes; needs the SH database).**
- Protects: claim 2's only informative stratum (cc-dx; cc-date is at ceiling) and the date-question gains.
- Design: for each cc-dx and date item, check whether the diagnosis name first appears verbatim in an earlier
  encounter than the ground-truth `first_encounter_id`; report accuracy of every policy on the clean subset.
- What changes the paper: if a sizeable share of gold labels contradicts the text, the cloud ceiling (0.875 on cc-dx)
  is partly label noise and the confirmation needs rescoring on the clean subset.

## 5. Optional experiments

1. **LLM attacker on linkage-gated payloads** (GPU, about 15 min). Removes the circularity in C3. If R2 is run, add
   the gated payloads as a fifth arm at no extra job.
2. **Attribute inference of masked diagnoses** (GPU, about 30 min). Give the 9B the round-15 masked whole record and
   ask it to name the `[CONDITION]` spans; score against the registry. This is the teammate's collateral-inference
   question asked of this gateway, and it ties the two projects together.
3. **Escalation-pattern leakage** (CPU). Related-work idea 3: does a patient's sequence of no-call / excerpt /
   whole-record decisions predict diagnosis category (AUC)? Round 13 already shows 18.5% vs 0.5% escalation by
   question type.
4. **Free-text questions without options** (GPU, 2-3 h). Earlier review F1. The privacy accounting counts option
   text, and the presence options carry the gold diagnosis; a no-option question set would show how much linkage is a
   multiple-choice artefact. Out of scope for a full pipeline, but R2's question-only arm covers the attack side.
5. **Stronger local model** (CPU partly). The 4B answers from the main study exist for LongHealth order 0. Exposure
   depends on the escalation rate; showing the k-curve for a second local model would make the dependence explicit.
   Needs 4B letter probabilities (GPU, about 1 h) for the confidence gate.

## 6. Claims to cut or soften now

- `disclosure-gateway-report.md:20-24` and section 5: do not call the round-12/13 policy "repaired" or a confirmed
  design without the per-patient result from C1/R1 next to it. Lead with "accurate on per-question metrics, sends every
  LongHealth patient's de-identified record".
- `:28`, `:174-185`: "ten look-alikes" → "ten registry entries of the same sex and age ±5". State that the question
  names one of the patient's diagnoses and the decoys were not matched on it.
- `:191-193`: the linkage-gate linkage numbers are scored by the gating attacker. Keep the accuracy result; drop or
  qualify the 1-2%.
- `:132-133`: "removes the surname and birth date from everything sent" → "removes the known surname and the birth
  date in the four formats the redactor knows; the same detector finds the birth date in only 65% of raw records".
- `:166`, H22: on Synthetic Hospital "de-identification" removes provider names and shifts dates only; do not cite it
  as evidence that de-identification costs nothing.
- `:15-17` and section 2: the bounded policy's replicated gains depend on option text in retrieval (H17: −2.25 to
  −3.75 points without it). It is no longer the paper's design; move to an appendix or one sentence.
- `:161`: report the cc-dx stratum as the result (+7.5 [+3.5, +11.5] over local); the overall +4.0 averages in 200
  ceiling items. The non-inferiority margin of 3 points over all 400 is effectively 6 points on the informative half.
- `:200-201`: "what protects a patient is not being sent at all (74% ...)" is per question. Per patient over many
  questions almost no patient avoids a call (LongHealth: 54% of questions call the cloud).
- Related work: per-patient accounting is stated narrowly already (`related-work.md:101-104`). Keep that. The
  re-identification finding needs the same treatment: diagnosis lists as quasi-identifiers against a registry is a
  known risk; the contribution is measuring it for this gateway.
- Process: fifteen rounds in about 38 hours with self-timestamped pre-registrations (git log on
  `docs/prereg_draft_retrieval.md`). Say this plainly in the paper and mark which hypotheses were confirmatory on
  untouched data (rounds 6, 10, 13).

## 7. Merge with the teammate's work

Merge. The overlap is direct, and each project covers a hole in the other.

- Session accumulation (`reports/session_abstention/.../analysis.md`, Part A) is claim 1 measured with fixed-share cuts
  over 50 random question orders. It is the same finding with better order handling and weaker policies. Two papers
  with this result would compete for the same reviewers.
- Collateral inference (`reports/collateral_inference/.../analysis.md`) shows a 30% cut lets readers recover withheld
  facts (+0.13 to +0.22 over placebo). That is the attribute-inference counterpart of this report's identity linkage:
  minimisation fails on what is not sent as well as on who it is about.
- Knowledge dependence (gate: ABANDON) and the abstention half of session-abstention (all readers NOT USEFUL) are
  negative results that belong in a short appendix at most.

Combined story, as I would write the abstract: *Clinical gateways that send a small model's hard questions to an
external LLM are judged per question. Over a patient's questions, that view fails in three ways. Coverage: cut-based
and cascade policies that send 6-26% per question send most or all of each record within 5-17 questions (two
datasets, random question orders). Identity: removing known identifiers and masking unneeded diagnoses leaves the
patient linkable to a registry from the diagnoses the questions themselves name. Inference: facts never sent can be
recovered from the parts that were. An accurate confidence-and-agreement cascade passes per-question checks and fails
all three.* Ishaan's ported setup is already the base of this project (`disclosure-gateway-report.md:206-208`), so the
code merge is small. Use his 50-order replay for the k-curves in R1.

## 8. Points from the earlier REVIEW.md still open

Read after writing sections 1-7. Closed: F2 (threat model, identifier and diagnosis counts, question and option text
counted, Presidio as a detector), M1 (round 12/13 de-identify-then-send), M3's per-type results, string-match
baseline and in-record distractors (round 13), M4 (over-claims rewritten), M6's permutation tests and Holm, M7
(related work), round 9, unparsed answers, fp16 caveat, date-shift caveat, round results in the prereg file.

Still open:

- **F1, partly.** Option text is out of retrieval since round 12, but every answer is still a five-way pick and the
  agreement trigger compares letters. Option text still enters the payload and the linkage analysis (see my R2 and
  optional 4). The paper must say the whole pipeline is multiple-choice.
- **M2.** No stronger local model and no frontier cloud model. The frontier part is deferred by the authors and is out
  of scope for now; the stronger-local part is my optional 5. The "cloud runs on the hospital's own GPUs" objection
  should be answered in the threat model: the 9B stands in for an external provider, and the attack results are a
  lower bound because a stronger provider model is a stronger attacker.
- **M3, date labels.** The "first documented" label audit (6 of 102 matched the first verbatim mention) was never
  done, and round 13's informative stratum (cc-dx) depends on the same label. This is my R5.
- **M5, partly.** The k-curve and budget frontier exist, but with one question order, no bands over orders and no
  extrapolation beyond 20 questions; the repaired policy is not on the curve at all. This is my R1 and R4.
- **M6, partly.** Holm covers only the bounded-policy family, not H20-H25. The second fresh confirmation it asked for
  was of the bounded policy, which the paper no longer proposes, so that request is moot; a confirmation of the
  per-patient finding on new patients (R4) takes its place.
- **Minor.** Cost and latency are still not reported. Database download and checksum instructions: I did not check.
  Figure against data file: neither review checked it.
