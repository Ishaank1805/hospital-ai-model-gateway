# Third external review: disclosure gateway study (commit fd0ed5d)

Same reviewer as `REVIEW-2.md`. Written 2026-11-20. I read report v3, the new pre-registration sections (review-2 CPU
analyses, round 16 and its results), `scripts/review2_cpu.py`, `router_bench.py`, `round16.py`, `round16_eval.py`,
`sh_items.multi`, the diffs to `linkage.py` and `linkage_gate.py`, and the committed result files. No compute was
launched. The Synthetic Hospital database is only on the cluster, so every Synthetic Hospital number below is checked
against the committed JSON files and not recomputed. Each place where that matters says so.

## 1. Verdict

**READY AFTER MINOR EXPERIMENTS.** One small GPU job (about 1 h on one 4× 2080 Ti job) plus a CPU diagnostic. The
coverage half of the paper is ready to draft now. The identity half should wait for M1 below, because its defence
result rests on a masker that only removes exact diagnosis names.

| | Score (1-10) |
|---|---:|
| Workshop acceptance with the current experiments and the section-4 edits | 6 |
| After M1 and the section-4 edits | 7 |

The authors did what review 2 asked, and two results came out more interesting than before. The hard-negative attack
reversed round 15's "the question alone identifies the patient" (questions + options 0.44 / 0.74 vs payload 0.92 /
0.91). Round 16 gives the coverage finding a second dataset and 100 patients. The story now holds together: accurate
on per-question checks, exposed per patient, linkable from what is sent.

## 2. Correctness problems in the new code or numbers

**Verified.**
- I recomputed R1 for LongHealth from committed answers with the committed `review2_cpu.accounting` and
  `sentence_sets`. Repaired design: 20/20 patients get a whole record, median first at k = 3, share after
  1/3/5/10/20 = 0.260 / 0.588 / 0.762 / 0.941 / 1.0. 50% fallback: 0.131 / 0.331 / 0.468 / 0.692 / 0.864, 0/20.
  Both match `review2-cpu.json` exactly.
- Router bench: the oracle row (0.900, 49 escalations, 18/20) matches my own replay from review 2.
- Round 16 numbers in the report and pre-registration match `round16-eval.json`: Part A table, H26-H27, gated arms,
  Part B accuracy, H28-H29, per-patient accounting and linkage by k.
- `sent_by_k` now adds the whole record once per patient (`round16.py:93-94`), which fixes C7.
- `linkage.attack` keeps its old behaviour after the refactor into `ranks` (`linkage.py` diff).

**Not verified (needs the SH database):** Part A candidate sets, Part B gold labels, R3, R5, anonymity sets and the
escalation-pattern test.

**P1. Most "hard negatives" do not match on everything the summary says.** Fully matched sets (decoys sharing sex,
age ± 5 and every named diagnosis) are 3.8% / 2.3% of round-10-set sets (10 / 50 candidates) and 10.5% / 8.6% of
round-13 sets (`round16-eval.json`, `share_candidate_sets_fully_matched`). Otherwise `round16.py:48-50` ranks decoys by
shared named diagnoses, then sex, then age gap. Typical decoys therefore share the named diagnosis but are more than
5 years off in age, or miss a named diagnosis. Payloads carry unshifted ages ("NN-year-old"); questions do not. So
part of the 9B's payload advantage (H26) may be age. On the round-10 set the dx-only baseline already gets 0.926 vs
the 9B's 0.923, so diagnosis names suffice there. On round 13 the 9B beats the baseline (0.905 vs 0.783), and that gap
is where age or medications could be doing the work. I could not inspect decoy ages without the database.

**P2. The masker leaves what the 9B uses.** On masked payloads the dx-only baseline falls to 0.48-0.51 while the 9B
stays at 0.83-0.88 (10 candidates, `round16-eval.json`). The masker (`round15.py:36-44`) replaces only exact registry
diagnosis names of at least 6 characters. Three things go through untouched. Paraphrased diagnoses: the R5 audit
itself says notes paraphrase them. Home medications, which are in every attacker profile (`round15.py:29-31, 59-61`).
Ages. My inference: one of these carries the residual linkage. "Masking lowers this only to 83-88%" is true for
exact-name masking and says nothing yet about minimisation in general.

**P3. Linkage-by-k compares different patients.** `round16.py:85-86` uses one seeded order (not 50), and only
patients with a call so far enter each k: 12, 40, 58 and 49 patients at k = 1, 3, 5, 10. At k = 10 only patients with
10 questions are left. "0.83 → 0.98" is a cross-section of four different groups, and k = 1 rests on 12 patients.

**P4. "Median first at question 4" is conditional.** `review2_cpu.py:63-68` collects the first whole-record index only
for orders that have one. For round 16 that means among the 47% of patients who get a whole record.

**P5. Escalation pattern is underpowered, not null.** 100 patients and 2 × 17 category tests, with 3 hits where 1.7
are expected by chance. "No signal detected at 100 patients" is supported; "reveals little" is not tested at a useful
power.

**P6. Stale sections.** Report v3 still describes the earlier setup in "Setup" (two 400-question SH sets; whole-record
fallback and bounded as the only policies; Holm across the bounded family only). Section 1's table and section 2 still
headline the bounded policy, which uses option text. H20-H29 have no multiplicity adjustment.

## 3. Remaining required experiment

**M1. What carries the residual linkage, and does stronger minimisation stop it? (GPU about 1 h in one job, plus CPU
minutes on Ada).**
- Protects: the identity claim, and specifically "payload cleaning does not stop re-identification".
- CPU diagnostic: for every Part A set, report decoy sex match and age gap. Split the H26 and H27 results by fully
  matched vs relaxed sets, and by whether all decoys are within ± 5 years.
- GPU attack arms (10 candidates, the same 235 patients, 9B attacker plus the dx-only baseline): (a) masked plus
  registry home-medication names masked; (b) (a) plus ages replaced by 10-year bands; (c) plain and
  questions + options with decoys constrained to sex and age ± 5 first, named diagnoses relaxed second (the reverse of
  the current order). About 235 × 4 ≈ 950 prompts, about 15-20 min.
- GPU accuracy: the cloud 9B on the arm-(b) masked 5% cut and whole record for the non-confident items of the
  round-10 set and round 13 (about 660 answers, about 30-40 min, the size of round 15). Score the masked cascade
  against the unmasked one (an H24-style non-inferiority test).
- What changes the paper: if (b) brings the 9B near the dx-only baseline or near chance at small accuracy cost, the
  identity section gains a positive result ("exact-name masking fails; masking medications and ages works, at X
  points"). If linkage stays above about 0.8, the claim becomes much stronger than now. If (c) cuts H26 sharply, the
  "payload identifies beyond the question" result is mostly age, and the summary must say so.

Nothing else is required for a workshop paper. Free-text questions, frontier models and the collateral-inference test
on gateway payloads (review 2, optional 2) stay optional. The frontier models are out of scope for now.

## 4. Claims in report v3 to cut or soften

- Summary, Identity bullet: "ten look-alikes sharing sex, age and the diagnoses the questions name" → "ten registry
  entries chosen to share the named diagnoses, sex and age where possible (fully matched in 2-10% of sets)" (P1).
- Same bullet: "against 31-43% from the questions alone" uses the question-only arm, but the gateway sends options
  too. Use questions + options, 44% / 74%, which is also the H26 comparison.
- Same bullet: "rising to 98% after ten questions" → state that this is round 16, one question order, patients with a
  call so far (12 at k = 1, 49 at k = 10) (P3).
- Same bullet and section 6: "Masking unneeded diagnoses lowers this only to 83-88%" → "masking exact diagnosis names
  ..."; add that medications, paraphrases and ages are not masked (P2), until M1 says otherwise.
- Summary, Identity bullet: on the round-10 set a no-model diagnosis-overlap baseline matches the 9B (0.926 vs 0.923).
  Say so. The linkage comes from diagnosis names in the payload, not from LLM reasoning.
- Summary, Coverage bullet: "95% of each record's clinical words ... within 10 questions" → "on average 95% (patient
  bootstrap 0.89-0.98 for sentences)". Round 16: "median first at question 4 among the 47% who get one" (P4).
- Summary, What-does-not-fix-it bullet: "Escalation counts alone reveal little (diagnosis categories at chance)" → "no
  signal detected in 100 patients" (P5).
- Round 16 accuracy: local is already 0.944, cc-date and presence are at ceiling, and the gain is +3.4 on cc-dx and
  +2.7 on date. Lead with those rather than "+1.6 over a strong local model".
- Setup, section 1 and section 2 (P6): rewrite Setup for the current design and data. Move the bounded policy's
  accuracy table to an appendix. Lead section 1 with the 50-order table from section 7, not the fixed-order
  bounded/whole-fallback table. Either Holm-adjust the confirmatory family H20-H29 or say it is unadjusted.
- Limitations, "Attacker setting": also state that the attacker profiles include home medications, and that the
  registry's diagnosis lists are the generator's ground truth, the best case for the attacker.

## After M1 (round 17, commit 60477c1)

**Verdict changes to READY TO DRAFT (workshop).** M1 answered the question it was asked. With decoys matched on sex
and age (99-100% of sets), the payload still beats questions + options (H32: +0.27 and +0.17). The round-16 split
shows H26 holds where all decoys match sex and age (+0.35 on the round-10 set). Masking medications and banding ages
adds nothing over diagnosis masking, under both decoy rules. No further experiment is required for a workshop paper.
Score: 7/10.

Checked against `round17-eval.json` and the code. Not recomputed: everything needs the SH database.

Code (no blocking bug):
- `round17.py:75-77`: the medmask payload decides escalation with the strong-masked gate answers, so medmask is not
  exactly what a medmask-only policy would send. This is documented in the docstring and only touches the descriptive
  medmask − masked contrast.
- `round17.py:30`: the age regex covers "NN-year-old", "NN year old" and "age(d) NN", not "NN y/o", "NNyo" or
  "Age: NN". The diagnosis masker skips registry names under 6 characters (`round15.py`), so short names and
  abbreviations stay. Either could carry part of the residual linkage.

Claims that overreach in the updated summary and section 6:
- "Masking every diagnosis, medication name and age" → "masking exact registry diagnosis (≥ 6 characters) and
  medication names and three age phrasings".
- "what identifies the patient is clinical content that exact-string masking does not touch" is an inference. No arm
  isolated it. Write "presumably", and list short names, abbreviations and paraphrases as candidates.
- "costs at most a point": the point estimates are −1.0 and −0.8, but the round-10 lower bound is −2.9. Report the
  interval.
- State the floor: with sex/age decoys, questions + options alone reach 0.69 / 0.74. On the round-10 set, masking
  removes about a quarter of what the payload adds beyond the question (0.07 of 0.27); on round 13, none is detectable
  (H30 not shown).
- Section 6: "H26 holds in every stratum with enough patients, including ... round 13 +0.093 [0.000, +0.209]". A lower
  bound of 0.000 fails the pre-registered rule. Cite H32 for round 13 instead.
- Section 6 heading still says "rounds 14-16".
