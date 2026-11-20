# Review 4 (external, blind to reviews 1-3 while writing sections 1-7)

Commit reviewed: 0b8bcd7 (`vikesh/exp/lh-disclosure-review`). Written 2026-11-20. Sections 1-7 were written before I
opened `REVIEW.md`, `REVIEW-2.md` or `REVIEW-3.md`; section 8 was written after.

What I read: the report (draft v3), the pre-registration and its git history, `related-work.md`, the round 12-17
result files, `linkage.json`, `review2-cpu.json`, `router-bench.json`, and the code of rounds 13, 15, 16 and 17,
`linkage.py`, `router_bench.py` and the masking and candidate-set helpers. I also read the teammate's three analyses on
`origin/ishaan-exp/session-abstention`. The Synthetic Hospital database and LongHealth are not on this machine, so I
could not recompute anything that needs gold letters, registry profiles or record text. Section 3 says exactly what I
recomputed and what I took on trust.

## 1. The paper's claims as I understand them

1. Local-cloud clinical QA gateways are judged per question. Judged per patient, over all of a clinician's questions,
   an accurate gateway sends the whole de-identified record of nearly every patient within a few questions.
2. A concrete gateway (redact known identifiers, shift dates, answer locally if the 2B is confident or agrees with the
   9B on a redacted 5% excerpt, else send the de-identified whole record, no option text in retrieval) beats the local
   model and is non-inferior to the cloud reading the original record (rounds 13 and 16, pre-registered).
3. Against a provider with a registry of the 1,268 Synthetic Hospital patients, what this gateway sends identifies
   the patient among ten look-alike registry entries 0.91-0.96 of the time, clearly above what the questions and
   options alone give (H26, H32).
4. Smaller fallbacks, exact-string masking of diagnoses, medications and ages, Presidio, and a linkage-aware gate
   either leave most of the linkage or remove the accuracy gain.
5. The per-patient exposure is a property of the whole-record fallback, not of router quality (oracle router bench).

## 2. Verdict

**READY AFTER MINOR EXPERIMENTS.**

Workshop-acceptance score (ClinicalNLP / PrivateNLP / ML4H workshop track), 1-10:

- Now: **5/10.** Borderline. Honest, well-documented, many pre-registered tests. But the coverage half is close to
  arithmetic, and the identity half rests on an attacker set-up a privacy reviewer will poke at in three places:
  the candidate sets are built around the true patient, the registry is the generator's own ground truth, and the
  only defences tried are string-level, while the closest prior work (PrivMeSA, Need to Know) uses LLM rewriters.
- After E1-E3 below: **7/10**, whichever way E3 comes out. Each of E1-E3 is under half a day on one 4-GPU Ada job.

## 3. Correctness problems in code or numbers

What I recomputed from committed files (CPU, `uv run --isolated --no-project`, the repo's own `lh_common.choice` and
the `pipeline.conf_of` rule re-implemented):

- Round 13 from `round13/local.jsonl` and `cloud.jsonl`: confident 0.7375, escalated 0.095. Matches the report.
  Two local whole-record answers do not parse (scored wrong). The report only claims "at most 1 of 400" for rounds
  1-7, so that sentence is not wrong, but say "2 of 400" for round 13 if the sentence moves.
- Round 16 from `round16/*.jsonl`: confident 0.825, escalated 0.069, 47 of 100 patients with at least one escalation,
  question counts 10/9/8 for 59/25/16 patients. All match. 2,072 part-A and 159 part-B attack replies, none
  unparsable by `hit()`.
- `linkage.json`, `round16-eval.json`, `round17-eval.json`, `router-bench.json`, `review2-cpu.json`: every attack,
  coverage and router number quoted in the Summary and sections 6-7 matches the files. The "quarter" in the Summary is
  0.069 / 0.269 = 0.26 (round-10 set). Correct.
- Not verified (needs the database or LongHealth): all accuracies and their bootstrap intervals, the decoy sets
  themselves, the masking output, the label audit (R5), the Presidio check, and the LongHealth sentence-share curves.

Problems:

1. **The whole-record coverage numbers are predicted by the escalation rate alone.** If each question escalates with
   probability $e$, a patient with $n$ questions gets the whole record with probability $1-(1-e)^n$. Round 16:
   $e = 0.069$ gives a predicted 0.489 of patients, observed 0.47 (I computed this from `round16/*.jsonl`).
   LongHealth: $e = 103/400$ gives $1 - 0.7425^{20} = 0.997$ (observed 20/20) and a median first escalation at $k = 3$
   (observed 3). Oracle router: $e = 49/400$ gives $1 - 0.8775^{20} = 0.93$, about 18.5 of 20 (observed 18) and median
   first at $k = 6$ (observed 6). This is not a bug, but the paper presents these as measured findings, and a reviewer
   will see that they follow from one number. Only the excerpt-overlap curves (50% fallback, bounded policy) carry
   information that the escalation rate does not.
2. **Candidate sets are centred on the true patient** (`scripts/round16.py:40-53`, `scripts/round17.py:55-64`). In the
   *dx* rule the decoys left after the fully matched ones are sorted by closeness in age to the true patient (line 49);
   in the *sa* rule all decoys are within ±5 years of the true patient. So the true patient's age sits near the middle
   of each set, and when named diagnoses are only partly shared, the true patient is the one entry that holds all of
   them, which also makes it the entry with the most overlap with the others. A no-text attacker can use either
   structure. Paired differences between arms (H26, H27, H30, H32) are mostly protected because every arm uses the
   same set, but the absolute rates in the Summary (0.91-0.96, and the 0.69/0.74 floor) are not. Nobody has measured
   the no-text rate. See E1.
3. **The registry is the generator's own ground truth.** `R15.profiles` reads `primary_diagnoses`, `comorbidities` and
   `home_medications` from `longitudinal_patients`, the same table the synthetic notes were generated from. The
   attacker's registry and the record are two views of one source, with identical diagnosis strings. A real external
   registry (claims data, a data broker) is coded differently and is incomplete. `review2-cpu.json` R3 shows the string
   attacker falls from 0.47 to 0.10 with category-level knowledge, but the 9B attacker, which is the headline, was
   never tested with a degraded registry. See E2.
4. **Attack payloads are truncated at 6,000 words** (`scripts/round15.py:24`, `:59`), keeping the start. Multi-question
   payloads put each question's text and excerpt first and the whole record later, so for long concatenations the
   attacker may never see the record. Round-16 attack prompts reach 17,738 tokens (146 over 7,500), but registry entries
   are in the prompt too, so I cannot tell from token counts how many payloads were cut. Report the share truncated.
   If it is not small, this works against the attacker, so it does not inflate any headline.
5. **Two different notions of "a diagnosis name is present."** The masker uses word-boundary regex
   (`scripts/round15.py:38`); the string attacker and the no-model baseline use substring search
   (`scripts/linkage.py:50`, `scripts/round16_eval.py:31`). So "asthma" counts inside "asthmatic" for the attacker but
   is not masked. This is why the no-model baseline on masked payloads (0.74 / 0.64) sits slightly above the
   questions + options rate (0.71 / 0.60) in `round17-eval.json`. The effect is small. Use one matcher, or say which
   one each number uses.
6. **Linkage after $k$ questions is not a curve** (`scripts/round16.py:95`). Each $k$ covers a different group of
   patients (12 / 40 / 58 / 49), and $k = 10$ is limited to the 59 patients with 10 questions. The report says so, but
   the Summary and any figure must not show it as one rising line. Report it on a fixed group (the 49 patients with a
   call by question 10, at every $k$) or drop it.
7. **Mixed denominators in the section 6 table.** The string column counts patients without a cloud call as chance;
   the 9B columns use only patients with a call. Both are stated in the text, but readers compare across a row. Split
   the table, or give both attackers the same denominator.
8. **"95% of each record's clinical words are sent within 10 questions" (Summary).** This is a mean over 20 patients
   (sentence share at $k = 10$ is 0.94 [0.89, 0.98] in `review2-cpu.json`). Write "on average".

I found no error that changes a reported number.

## 4. Required experiments before drafting (ranked)

**E1. Candidate-set control for the 9B attacker.**
- Claim protected: the absolute linkage rates (0.91-0.96 of patients among ten, and the 0.69/0.74 floor from
  questions + options).
- Design: on the exact round-16 *dx* sets and round-17 *sa* sets (10 and 50 candidates):
  (a) CPU, no text: pick the entry with median age; pick the entry with the most diagnosis overlap with the other
  nine; report top-1.
  (b) 9B, mismatched payload: give the 9B another patient's plain payload (a random patient from the same set, same
  sex) with this patient's candidate set, and report how often it picks the set's reference patient. Expected 0.10 if
  the sets do not leak.
  (c) 9B, empty payload ("No text was sent."), same sets.
- Cost: (a) is a CPU job on Ada; (b) and (c) are about 235 × 2 rule sets × 2 arms ≈ 950 short prompts, under 1 hour on
  one 4-GPU job.
- What changes the paper: if (a), (b) or (c) is above about 0.2, the paper must report linkage as lift over that
  floor and rebuild the decoy rule (for example, sample decoys from the same sex and age band without centring them
  on the patient). If all three stay near 0.10, the headline numbers stand and the paper gains a sentence that
  pre-empts the most obvious attack-design objection.

**E2. 9B attacker with a realistic registry.**
- Claim protected: "what the design sends identifies the patient" (claim 3), which is the paper's main privacy result.
- Design: same patients, *sa* decoys, arms plain, masked and questions + options. Change only the registry lines the
  9B sees: (i) each diagnosis kept with probability 0.5 and no medications; (ii) diagnosis categories only, plus age
  and sex. These are the R3 settings already used for the string attacker, so the two attackers become comparable.
- Cost: about 235 × 3 arms × 2 registries ≈ 1,400 prompts, about 1-2 hours on one 4-GPU job.
- What changes the paper: if the 9B with categories stays well above the questions + options floor, the identity
  claim survives a much weaker attacker and becomes the paper's strongest result. If it falls to near chance, the
  Summary must say "identifies the patient *against a registry that holds diagnosis names*" in its first sentence,
  and the threat model section must argue who holds such a registry.

**E3. One LLM-based minimiser (the defence a reviewer will ask for).**
- Claim protected: "what does not fix it" (claim 4) and the untested hypothesis that the residual linkage is
  clinical content that exact-string masking misses.
- Design: PAPILLON / Need-to-Know style, no training. On every non-confident question of the round-10 set and round
  13, the local 2B rewrites each payload (the 5% excerpt, and the whole record for escalations) under the
  instruction "keep only what is needed to answer this question; remove or generalise every other diagnosis,
  medication, procedure, finding, age and date". Then the 9B answers from the rewrite (cascade as before) and the 9B
  attacker runs on the rewritten payloads with *sa* decoys. Pre-register two tests: rewritten cascade − cascade
  (non-inferiority, −3 points), and rewritten − plain linkage (lowers). Also report rewritten − questions + options
  linkage; that difference is the payload's residual contribution.
- Cost: about 280 excerpt rewrites and 130 whole-record rewrites by the 2B (whole records about 3k tokens in, at
  most 1k out), then about 400 9B answers and 470 attack prompts. Roughly 3-4 GPU-hours, one sharded 4-GPU job.
- What changes the paper: if linkage falls to the questions + options floor at small accuracy cost, the message
  changes from "nothing fixes it" to "string masking fails; LLM minimisation removes the payload's contribution, but
  the question and options leave a floor that no payload defence can touch". That is a better paper. If linkage stays
  high or accuracy drops past the margin, the negative claim becomes much stronger, because it now covers the
  defence family the closest prior work uses.

Not required: free-text questions, a frontier cloud model, MIMIC, more LongHealth patients. These are limitations to
state, not experiments to run before drafting.

## 5. Optional experiments

- **Closed-form coverage (CPU, minutes).** Plot predicted $1-(1-e)^n$ against observed, for every policy and dataset,
  as one figure. It turns problem 1 into a result that generalises past these benchmarks.
- **Collateral inference with the 9B reader** (if merging, section 7): rerun the teammate's real-vs-placebo recovery
  with Qwen3.5-9B and the cascade's own excerpts, so both halves of a merged paper use one model pair. About 2,000
  short prompts, 1-2 hours.
- **Linkage across sessions with per-call surrogate keys** (related-work idea 4): CPU on existing payloads.
- **Masker coverage audit (CPU on Ada):** count registry diagnoses that appear in the masked payloads as
  abbreviations or partial names (for example, "COPD", "type 2 diabetes"). Cheap evidence about what carries the
  residual linkage, even if E3 is run.

## 6. Claims to cut or soften now

- **Coverage as a finding.** Present whole-record coverage as a consequence of the per-question escalation rate (the
  formula above), with the measured curves as confirmation. Keep the 50%-fallback and bounded-policy curves as the
  empirical part. "Routing does not fix coverage" becomes: any router with escalation rate $e$ sends whole records to
  a share $1-(1-e)^n$ of patients; the oracle has the lowest $e$ and still reaches 0.9.
- **"They fail on both coverage and identity."** Fail against what? State the criterion (for example, "the provider
  receives the whole record" and "the provider can single out the patient among ten registry look-alikes").
- **"Matches the cloud" (Summary, round 13).** Non-inferior at a 3-point margin over all 400, which is about 6 points
  on the informative cc-dx half, and round 16 is near ceiling (local 0.944, cloud 0.948). Say both in the Summary.
- **Absolute linkage rates.** Until E1 and E2 report, qualify every 0.91-0.96 as "closed set of ten built around the
  patient, registry with the generator's own diagnosis names".
- **"What still identifies the patient is presumably clinical content"** is a hypothesis. Label it so, or test it
  (E3 and the masker audit).
- **"What does not fix it."** Until E3, restrict to "exact-string masking, smaller fallbacks, Presidio and a
  linkage gate".
- **Escalation-pattern null.** 100 patients and 17 categories is low power. Say "we detected no signal at this
  sample size", not that the channel is safe. The report mostly does this; keep it that way in the abstract.
- **Section 3 (rounds 1-8) and the bounded policy.** Most of these tests concern a policy the paper no longer
  proposes, and its gain came partly from option text. Move them to an appendix table; keep only round 1 (draft-
  conditioned retrieval) and the confidence gate in the main text.
- **Process.** Seventeen rounds in about two days with self-timestamped pre-registrations. Keep the Limitations
  sentence, and in the paper say which hypotheses were confirmatory (H20-H22, H26-H32) and which were exploratory.

## 7. Scope: alone or merged with the teammate's work?

The teammate's branch has three analyses: session accumulation (fixed-share cuts cover 52-85% of a LongHealth
record's clinical words by question 10), abstention (no reader abstains usefully: negative), collateral inference (a
30% cut lets readers recover withheld facts, +0.13 to +0.22 over a placebo cut, all three Qwen2.5 readers), and
knowledge dependence (abandoned).

**Alone**, this paper reads as: an accurate redacting cascade, then three per-patient measurements (coverage,
linkage, failed defences). Its weakest part is coverage, which is mostly arithmetic (problem 1). Its strongest part
is linkage. A reviewer may see the cascade as the contribution and ask why it is not a defence paper.

**Merged**, the paper becomes a measurement paper with one thesis, per-question disclosure accounting undercounts
per-patient exposure, shown through three channels:
1. what accumulates (coverage across a session: the teammate's fixed cuts plus this cascade, on one figure with the
   closed form);
2. what can be inferred beyond what was sent (collateral inference);
3. who it is about (registry linkage, this work's H26/H32 with E1-E3).
The cascade is then "an accurate design that passes per-question checks and still fails all three", which is the
role it plays best. The abstention result fits in one paragraph as a negative ("readers cannot tell when an excerpt
is insufficient, so a gateway cannot simply abstain instead of escalating"). Knowledge dependence stays out.

**Recommendation: merge**, as an 8-page ACL-style workshop long paper, with this work as the main body (linkage and
the cascade) and the teammate's accumulation and collateral inference as sections 3-4. Two conditions: the two
studies must share one definition of coverage (both already use clinical-word share over 50 seeded orders, so this is
easy), and the model families must be reconciled or the difference stated (Qwen2.5 readers there, Qwen3.5 here). The
optional 9B rerun of collateral inference fixes the second.

## 8. Earlier reviews: what remains open, and where I disagree

Read after sections 1-7 were written.

**Still open from earlier reviews.**
- Review 3 P6 / review 1 M6: Holm still covers only the bounded-policy family (report, Setup). H20-H32 are
  unadjusted. Either adjust the confirmatory family or say "unadjusted" next to each verdict.
- Review 3 section 4: "95% of each record's clinical words" is still in the Summary (my problem 8), and round 16
  still leads with "+1.6 over a strong local model" instead of the cc-dx and date strata (+3.4, +2.7).
- Review 3 P4: "median first at question 4" in section 7 is conditional on the 47% who get a whole record. It still
  reads as unconditional.
- Review 3 P3 / my problem 6: linkage after $k$ questions is still four different patient groups.
- Review 2 optional 2 (attribute inference of masked diagnoses) was not run. It matters more if the papers merge,
  because it is the bridge between collateral inference and linkage.
- Review 1 minor: cost and latency are still not reported. No review, including this one, checked the figures against
  their data files.

**Where I disagree.**
- **Review 3's final verdict (READY TO DRAFT, no further experiment).** I think three cheap experiments are still
  needed (E1-E3). Review 3 asked M1 to find what carries the residual linkage. Round 17 ruled out exact medication names
  and ages but did not identify the source, and the report now says "presumably". E3 tests the obvious remaining
  candidate with the defence family the closest prior work uses.
- **The decoy fixes may have created a new problem.** Review 2 C2 and review 3 P1 (rightly) said the decoys were too
  easy, and the authors responded by drawing decoys ever closer to the true patient (shared named diagnoses, nearest
  age, same sex and age ± 5). No review asked whether sets built around the patient let an attacker find the centre
  without reading the text. E1 is the control for that. I expect it to come out near chance for the 9B, but the
  number has to be in the paper.
- **The registry point is a limitation in review 3; I think it needs an experiment.** Review 3 asked only for a
  Limitations sentence saying the registry is the generator's ground truth. Review 2 R3 measured the effect of a weaker
  registry, but only for the string attacker, whose top-1 dropped to 0.10 with categories. The headline attacker is the
  9B, which reads paraphrases. Whether the identity claim survives a weaker registry is E2, and it decides how the
  Summary's identity sentence must be worded.
- **Questions only vs questions + options.** Review 3 asked to replace the questions-only rate with questions +
  options in the Summary, because the gateway sends options. That is right for this gateway, but the paper should
  report both: questions only (0.32 / 0.43, *dx* decoys) is the nearest thing the study has to a free-text gateway,
  and it shows how much of the floor is a multiple-choice artefact (review 1 F1, still open in spirit).
- **Review 1 M5 asked to extrapolate coverage to 50-100 questions with paraphrased questions.** The closed form in
  my problem 1 does this without new questions, for the whole-record part. Only the excerpt-overlap part needs data.
- **Scores.** Review 3 ends at 7/10 now; I give 5/10 now and 7/10 after E1-E3. The gap is how much weight one puts on
  attack-design objections. A privacy-workshop committee will raise E1 and E2 first, and PrivMeSA (which uses an LLM
  rewriter on linked visits) makes E3 the comparison reviewers will expect.
- I agree with review 2's merge recommendation and with its three-channel framing, updated for H26/H32: the identity
  channel is no longer "the questions name the diagnoses" but "the payload identifies beyond the question".

## After E1-E3 (rounds 18-20, commit 34280ed)

**Verdict changes to READY TO DRAFT (workshop). Score 7/10** (8/10 if the merged paper is written well). E1 and E2
answered what they were asked, and E3 produced a defence frontier, which is a better result than a single pass or
fail. I do not ask for a third minimiser. A well-behaved rewriter is a research project of its own, and the paper can
say so.

Checked against the committed eval JSONs and the code. I did not recompute anything: the attack and accuracy scoring
needs the database.

- **E1 (H33).** Empty and other-patient payloads give 0.05-0.14 (`round18-eval.json`). The 9B reads the text. The no-text
  CPU attacker reaches 0.24-0.32, so the sets do carry a structural cue. The paper must give that number next to the
  headline, and must not say the sets are "unbiased". H33 used a Wilson bound instead of the pre-registered patient
  bootstrap. With one observation per patient the two are equivalent, and the deviation is disclosed. Fine.
- **E2 (H34).** With categories only, the 9B still links 0.51-0.61, and 0.51-0.53 with banded ages. So exact age is not
  the driver. This is now the paper's strongest privacy result: a registry without diagnosis names still links five to
  six times above chance. Minor: diagnosis names missing from the `diagnoses` table map to "other" (`scripts/round18.py:26-28`).
  Report how many entries that affects.

**Correctness problems.**
1. **The round-19 "LLM minimiser" is mostly the 2B's answer.** The rewriter sees the options (`scripts/round19.py:23-31`).
   451 of 556 outputs have 15 words or fewer, and the median is 8. So the minimised policy sends roughly the question,
   the options and the local model's answer. That is close to "do not send the record". The pre-registration says
   "degenerate". The Summary just says "an LLM rewriter".
2. **On the round-10 set, the string baseline beats the 9B on minimised payloads.** It reaches 0.833 on rewriter payloads
   against the 9B's 0.792, and 0.822 against 0.838 for the extractive selector. The questions-and-options floor under
   the same decoys is 0.692 for the 9B and 0.713 for the string baseline (`round19-eval.json`, `round20-eval.json`,
   `round17-eval.json`). Against the stronger of the two attackers, the rewriter leaves the round-10 set at 0.83, not
   "at the floor". Report linkage as the higher of the two attackers for every defence.
3. **Round 20 was designed after round 19's results.** It is exploratory and must be labelled so in the frontier table.

**Claims in the updated report that overreach or are now stale.**
- Summary, Identity: "Linkage needs a registry with diagnosis names: with categories only, the string attacker drops
  from 0.47 to 0.10". Round 18 contradicts the spirit of this, because the 9B stays at 0.51-0.61. Replace it with the
  9B numbers.
- Summary, Identity: "presumably clinical content ... (not tested directly)". Rounds 19-20 are the nearest test.
  Either cite them or cut the sentence.
- Summary, What-does-not-fix-it: "an LLM rewriter brings it down to the floor (0.74-0.79)". Write instead: "a 2B
  rewriter that in practice sent mostly its own short answer (median 8 words) lowers 9B linkage to 0.74-0.79 (the
  string baseline still reaches 0.83 on one set; floor 0.69-0.74) at −2.8 and −3.5 points, non-inferiority not shown".
- Add E1 to the Summary in one clause: "without the patient's text the attacker is at chance".
- Still unchanged from section 6 and section 8: "95% of each record's" (it is a mean); "matches the cloud" (non-inferior at
  3 points, about 6 on the informative half); "median first at question 4" (conditional on the 47%); Holm covers only
  the bounded family; the coverage formula is in the pre-registration but not in the Summary.

**Scope.** Unchanged: merge. E2 and the defence frontier make the identity channel the core of a merged paper.
Coverage there is the closed form plus the teammate's accumulation curves, and inference is collateral inference.
