# Per-question disclosure hides per-patient exposure in local–cloud clinical gateways (draft v3)

Revised 2026-11-20 after two blind reviews (`REVIEW.md`, F1-F2 and M1-M7; `REVIEW-2.md`, C1-C7 and R1-R5). Every number below comes from committed
result files (branch `vikesh/exp/lh-disclosure-review`; analyses in `scripts/review_analyses.py` →
`data/review-analyses.json`). The pre-registration with dated amendments is `docs/prereg_draft_retrieval.md`.

## Summary

A hospital gateway answers clinicians' questions with a small local model and sends hard ones to a stronger external
model with part of the record. Such gateways are judged per question. Counted per patient over all of a clinician's
questions, and against a provider that links calls to a patient registry, they fail on both coverage and identity,
including a design that is accurate and passes per-question checks.

- **Accuracy (pre-registered, new questions).** Redact known identifiers and shift dates; answer locally when the
  local model is confident or agrees with the cloud on a redacted 5% excerpt; otherwise send the de-identified whole
  record; never put option text into retrieval. On 400 new questions it beats local by +4.0 points [+2.0, +6.25]
  (+7.5 on the informative diagnosis-anchored half) and is non-inferior to the cloud reading the original record (round 13); on
  943 new questions about 100 patients, +1.6 [+0.5, +2.8] over a strong local model and non-inferior to the cloud
  (round 16).
- **Coverage.** The same design sends the whole de-identified record of all 20 LongHealth patients, at a median of
  the third question (50 random question orders); on average 95% of a record's clinical words are sent within 10
  questions.
  A perfect router that escalates only when it helps still sends 18 of 20 whole records. A bounded 50% fallback never
  sends a whole record but covers 56% of a record's clinical words within 5 questions and 90% after 20. On Synthetic
  Hospital patients with 8-10 questions, 47% get their whole de-identified record. These shares follow from the
  escalation rate e alone: a patient with n questions gets a whole-record send with probability 1 − (1 − e)^n (0.489
  predicted vs 0.470 observed in round 16).
- **Identity.** Against a provider holding a registry of the 1,268 Synthetic Hospital patients (diagnosis names,
  sex, age), what the design sends identifies the patient: among ten registry entries chosen to resemble the patient
  (same sex and age where possible, sharing the diagnoses its questions name where possible; all of these held for
  only 2-10% of sets), the 9B picks the right one 91-92% of the time, against 44% and 74% from the questions and
  options the gateway also sends (chance 10%). On the round-10 set a no-model baseline that counts shared diagnosis
  names does as well as the 9B (0.926 vs 0.923). With decoys matched on sex and age the payload still beats the
  questions and options (0.96 / 0.91 vs 0.69 / 0.74), so this is not age; the questions and options alone already
  set a floor of 0.69 / 0.74. Masking exact registry diagnosis and medication names and three age phrasings outside the
  question costs −1.0 [−2.9, +0.7] and −0.8 [−1.8, 0.0] points but leaves the 9B at 0.89 (the no-model baseline falls
  to 0.63-0.74): it removes about a quarter of what the payload adds over the question on the round-10 set and nothing
  detectable on round 13. The 9B reads the text (with an empty or another patient's payload it is at chance), and it
  still links with a weak registry: 0.77-0.88 when half the diagnoses are dropped, 0.51-0.61 with diagnosis
  categories only (5-6× chance), whereas the string attacker falls to 0.10.
- **What does not fix it.** Smaller fallbacks, exact-string masking and Presidio leave most linkage. A local 2B
  rewriter, which mostly returned its own short answer, lowered the 9B to 0.79 / 0.74 (the questions-and-options
  floor is 0.69 / 0.74; on the round-10 set the string baseline still reaches 0.83) at −2.8 and −3.5 points,
  non-inferiority not shown, erasing the gain over local on one set. Withholding the identifying calls removes the
  accuracy gain. We detected no diagnosis signal in the per-patient counts of calls and
  escalations (100 patients).

All experiments are multiple-choice on fictional (LongHealth, 20 patients) or synthetic (Synthetic Hospital) records,
with Qwen3.5-9B on our own GPUs standing in for the external provider and as the attacker.

## Threat model and measures

Adversary: an honest-but-curious external model provider that logs every call and links calls about the same patient
(the gateway sends no pseudonym, but record text identifies the patient). Harm: the provider learns identifiers and
clinical facts about a patient. We report, per patient and cumulatively over all their questions:

- share of the patient's record sentences sent (all policies);
- whether the patient's surname, birth date (four common formats), and main diagnosis reach the provider through the
  payload, the question, or the options (LongHealth, whose records name the patient);
- share of the patient's ground-truth diagnoses whose names reach the provider (Synthetic Hospital).

Question and option text counts as disclosed whenever the cloud is called. Earlier rounds reported per-question word
share; the per-patient measures supersede them.

## Setup

- **Data.** LongHealth task 1: 400 five-option questions, 20 fictional patients (records of 5,000-6,700 words; 20
  questions each). Synthetic Hospital v1.3 (fully synthetic, physician-validated) with questions generated from its
  ground truth: "which condition has been diagnosed" and "when was X first documented" (rounds 4-10: sets of 400 from
  275 and 230 patients, about 1.5-1.7 questions per patient); chief-complaint questions whose options all come from
  the patient's own record (round 13: 400 questions, one per patient); and a mixed set of 943 questions about 100
  patients, 8-10 each (round 16).
- **Models.** Local Qwen3.5-2B; cloud Qwen3.5-9B (both run on the same Ada 2080 Ti cluster; the "cloud" is a stand-in,
  see Limitations). Greedy decoding, fp16.
- **Policies.** Local only; cloud reads everything; *whole-record fallback*: local answer if confidence ≥ 0.95, else
  the cloud reads a 5% cut searched with the local model's draft answer, keep the local answer if they agree, else the
  cloud reads the whole record; *round-12/13 design*: the same with known identifiers redacted, dates shifted per
  patient, and the de-identified whole record as fallback (no option text in retrieval); variants with a 50% excerpt
  fallback (round 14) and with unneeded diagnosis names masked (round 15). The earlier *bounded* policy (20% cut
  searched with the two disputed options' text) is in the appendix.
- **Measures and statistics.** Per-patient exposure replayed over 50 seeded question orders, in sentences and in
  clinical words; registry linkage by a string matcher over all 1,268 Synthetic Hospital patients and by the 9B among
  10 or 50 registry entries. Patient-cluster bootstrap intervals; sign-flip permutation tests with Holm adjustment only
  within the earlier bounded-policy family (appendix); every other hypothesis is tested on its own at the 95% level.

## Results

### 1. Per-patient exposure (main finding)

![Cumulative share of the record sent against questions asked](figures/k_curve.svg)

| LongHealth (mean of 3 document orders) | Accuracy | Text per question | Record per patient | Surname sent | Birth date sent¹ | Main diagnosis sent |
|---|---:|---:|---:|---:|---:|---:|
| Local only | 0.783 | 0% | 0% | 0% | 0% | 0% |
| Cloud reads everything | 0.853 | 100% | 100% | 100% | 65% | 90% |
| Whole-record fallback | 0.859 | 26% | 100% | 100% | 65% | 90% |
| Bounded | 0.849 | 6% | 58% | 100% | 65% | 75-80% |

¹ Detected in four formats; the true rate is at least this. On Synthetic Hospital the bounded and whole-record-fallback
policies both disclose about half of each patient's diagnoses (44-52% vs 45-53%), mostly through question and option
text, while sending 11-12% vs 36-37% of the record.

With the whole-record fallback, half of a LongHealth record is out after about 4 questions and nearly all by 12. The
bounded policy grows by about 3 points per question and passes 50% at question 17 (figure). Per-patient budgets trade
accuracy almost linearly on LongHealth: 0.79 at 30%, 0.81-0.84 at 50%, the full 0.84-0.86 only at about 58%.

### 2. Accuracy of the earlier bounded policy

The bounded policy (20% cut searched with the disputed options' text) beat local by +3.5 to +7 points in five
evaluations (Holm-adjusted p ≤ 0.043), but its gain depends on option text in retrieval (section 4) and it is no
longer the paper's design; details in the appendix.

### 3. Supporting results (rounds 1-7)

| Round | Test | Result |
|---|---|---|
| 1 | Cut searched with local candidate answers vs question only (10%, LongHealth) | +16.3 pts [+12.3, +20.0] |
| 2 | Context-preserving cut vs plain cut | +6.3 pts [+4.0, +8.5]; local quoting: +1.0 (not shown) |
| 3-4 | Agreement cascade (whole-record fallback) vs cloud reads everything | Non-inferior on both datasets (−0.25, +0.25 pts) |
| 5-6 | Confidence gate before the cascade, confirmed on fresh patients | 0.932 vs 0.937; confidence flags local errors (AUC 0.87-0.92) |
| 7 | Per-patient date shifting of disclosed text | No accuracy cost (−0.5, +0.25 pts); one offset per patient is a weak defence (offsets can be recovered from known events; ages stay unshifted) |
| 8 | Contrast cut vs candidate-searched cut on escalated questions | +9.1 pts on Synthetic Hospital (significant), +6.9 on LongHealth (not) |

Disagreement beats random escalation by 5-6 points. Unparsed answers: at most 1 of 400 per condition, scored wrong.

### 4. Redaction, de-identification and option-free retrieval (round 12, after the review)

On LongHealth order 0 and the round-10 Synthetic Hospital set (both used before, so exploratory), the cloud answered
redacted inputs: the patient's known name and birth date, provider names and every date (one per-patient shift)
replaced in payload, question and options.

| Test (vs) | LongHealth | Synthetic Hospital |
|---|---|---|
| De-identified whole record vs original whole record (H18) | −3.25 pts [−6.0, −0.25], not non-inferior | 0.0 [−1.2, +1.3], non-inferior |
| Bounded, contrast searched without option text vs with it (H17) | −3.75 [−6.25, −1.5] | −2.25 [−4.6, 0.0] |
| Bounded without option text vs local | +2.25 [−1.5, +6.0] | +1.25 [−1.9, +4.4] |
| Redacted bounded (option contrast) vs local (H19) | +5.25 [+1.25, +9.25] | +3.25 [−0.0, +6.4] |
| Redaction's cost on the bounded policy | −0.75 | −0.25 |

Without option text in retrieval, the bounded policy's gain over local is small and not significant: much of its
advantage came from the options (review F1). Redacting known identifiers costs under a point and removes the
known surname and the birth date in the four formats the redactor knows from everything sent (0 of 20 LongHealth
patients, from 20 of 20 and at least 13 of 20); the same detector finds the birth date in only 65% of raw records, so
other date formats and identifiers the gateway does not know are not measured.

**Exploratory, designed after round 12:** the confidence + agreement cascade on redacted inputs, escalating to the
*de-identified* whole record (no option text in any retrieval query):

| Dataset | Accuracy | vs local | vs cloud reads everything (original) | Questions escalated |
|---|---:|---|---|---:|
| LongHealth order 0 | 0.845 | +6.75 [+3.25, +10.5] | −0.5 [−2.0, +1.25] | 26% |
| Synthetic Hospital round 10 | 0.915 | +8.0 [+5.2, +10.9] | −2.25 [−4.4, 0.0] | 23% |

It keeps most of the cloud's accuracy while never sending the patient's name, birth date, provider names or real
dates; it does send the clinical content of de-identified records for escalated questions. It has not been confirmed
on unused patients: only 112 unused Synthetic Hospital patients remain, with 9 date questions.

### 5. Confirmation on new questions (round 13, pre-registered)

400 new Synthetic Hospital questions, one per patient (these patients' other questions were used in earlier rounds):
"what was the chief complaint at the encounter on <date>" (cc-date) or "...where <diagnosis> was first documented"
(cc-dx). All five options are chief complaints from the same record, so none can be ruled out by its absence.
Policy frozen from section 4.

| | All 400 | cc-date | cc-dx |
|---|---:|---:|---:|
| Local 2B, closed book (no record) | 0.453 | 0.195 | 0.710 |
| Local 2B, whole record | 0.902 | 0.990 | 0.815 |
| Cloud 9B, original whole record | 0.938 | 1.000 | 0.875 |
| Cloud 9B, de-identified whole record | 0.945 | 1.000 | 0.890 |
| **Cascade, de-identified fallback** | **0.943** | 0.995 | **0.890** |
| Cascade − local | **+4.0 [+2.0, +6.25]** (H20 better) | +0.5 | +7.5 [+3.5, +11.5] |
| Cascade − cloud whole | **+0.5 [−1.25, +2.25]** (H21 non-inferior) | −0.5 | +1.5 [−1.5, +5.0] |
| Answered locally with confidence ≥ 0.95 | 74% | 98% | 50% |
| Escalated to the de-identified record | 9.5% | 0.5% | 18.5% |

Date-anchored questions are at ceiling for every reader, so the informative result is the diagnosis-anchored half:
+7.5 [+3.5, +11.5] over local, where medical knowledge alone already gets the local model to 0.71. The 3-point
non-inferiority margin over all 400 is about 6 points on that half. De-identification did not cost accuracy here (H22,
+0.75 [−0.5, +2.0)), but on Synthetic Hospital it only removes provider names and shifts dates (the records carry no
patient names or birth dates), so this is not evidence that de-identification is free; on LongHealth it cost 3.25
points (section 4). About 6% of the cc-dx labels are contradicted by the record text (the diagnosis is named in an
earlier encounter); without them the gain is +6.9 [+3.2, +11.2].

These are per-question numbers. Round 13 has one question per patient, so it cannot show per-patient exposure;
section 7 does.

### 6. Re-identification from what is sent (linkage analysis, rounds 14-17, Presidio)

Threat: the provider holds a registry of all 1,268 Synthetic Hospital patients (age, sex, primary diagnoses,
comorbidities, home medications) and links what it receives to an entry. Two attackers: a string matcher (registry
diagnosis names found in the text, ranked over all 1,268; chance 0.08%) and the 9B model choosing among registry
entries. Round 15 drew the 9B's nine decoys by sex and age only, so its 0.96 (and 0.90-0.92 from questions alone)
mostly asked "which of ten people has diagnosis X". Round 16 uses hard negatives: decoys sharing sex, age ± 5 and the
diagnoses the patient's questions name (all of them in 2-10% of sets, otherwise the most).

| What the provider received (patients with a cloud call) | String, full registry | 9B, 10 hard negatives | 9B, 50 |
|---|---:|---:|---:|
| De-identified whole record (round-13 / round-10 patients) | 0.88 / 0.69 | – | – |
| Everything the cascade sent, round-10 set (130) | 0.47 | 0.92 | 0.92 |
| ... with unneeded diagnoses masked | 0.28 | 0.83 | 0.80 |
| Questions + options only | 0.18 | 0.44 | 0.42 |
| Questions only | – | 0.32 | 0.28 |
| Everything the cascade sent, round 13 (105) | 0.18 | 0.91 | 0.83 |
| ... with unneeded diagnoses masked | 0.12 | 0.88 | 0.80 |
| Questions + options only | 0.07 | 0.74 | 0.56 |
| Questions only | – | 0.43 | 0.43 |

String-attacker rates are over all patients (those without a cloud call count as chance). The payload identifies the
patient beyond its question (H26: +0.49 [+0.40, +0.57] and +0.16 [+0.09, +0.24]); masking lowers the 9B's rate on the
round-10 set (H27: −0.09 [−0.15, −0.04]) but not significantly on round 13 (−0.03 [−0.07, 0.00]). Effective
anonymity set of the string attacker on the round-10 set: median 6.5 entries, unique for 44% of patients (masked:
22.5, 20%; questions + options: 25, 10%). Age and sex add nothing to the string attacker; diagnosis names do the work,
and the registry must hold them: with each diagnosis kept with probability 0.5, top-1 falls from 0.47 to 0.30, and
with categories instead of names to 0.10.

Attempted defences:

- **Smaller fallback (round 14):** a 50% de-identified excerpt costs 1.25-1.75 points and leaves linkage unchanged.
- **Linkage-aware gate (offline):** withholding any call that would let the string attacker rank the patient first
  with probability ≥ 0.5 removes the accuracy gain (−7.75 and −4.0 points). Its linkage against that same attacker is
  low by construction; against the 9B with hard negatives the gated payloads still reach 0.57 and 0.84 among ten.
- **Diagnosis masking (round 15):** costs −1.5 and −0.25 points and lowers linkage only modestly (above).
- **Masking exact registry diagnosis and medication names and three age phrasings (round 17):** with decoys matched on
  sex and age (all same sex and
  age ± 5 in 99-100% of sets), the 9B identifies the patient from what was sent 0.96 / 0.91 of the time, after
  diagnosis masking 0.90 / 0.89, after also masking medications 0.91 / 0.89, and after also banding ages into decades
  0.89 / 0.89 (round-10 set / round 13; questions + options alone 0.69 / 0.74). The strong masking costs −1.0
  [−2.9, +0.7] and −0.8 [−1.8, 0.0] points (non-inferior, H31) but adds nothing over diagnosis masking; it lowers the
  9B significantly only on the round-10 set (H30, −0.07 [−0.12, −0.03]), about a quarter of the 0.27 the payload adds
  over the question there. The payload beats the question with sex- and age-matched decoys (H32: +0.27 [+0.19, +0.35],
  +0.17 [+0.10, +0.26]), so the H26 result is not an age artefact. The residual linkage is read by the 9B but not by
  the string baseline (0.74 / 0.63 after masking). It falls when the clinical text itself is cut down: a 2B rewriter
  that replaces the payload with a few words brings the 9B to 0.79 / 0.74, near the questions-and-options floor
  (rounds 19-20, below). Forms the masker misses ("NN y/o", "Age: NN", registry names under six characters) may
  contribute; no arm isolates them.
- **Does the attacker read the text, and with what registry? (round 18)** With an empty payload or another patient's
  payload the 9B is at chance (0.05-0.14; upper bounds ≤ 0.14), so it reads the text; a no-text heuristic picks the
  true patient 24-32% of the time from the candidate set alone, which the 9B does not use. With a weaker registry the
  9B still links: half the diagnoses dropped 0.77-0.88, diagnosis categories only 0.51-0.61 (5-6× chance), unlike the
  string attacker (0.10).
- **LLM minimisers (rounds 19-20).** The local 2B, inside the hospital, minimises each redacted payload before it is
  sent. Asked to rewrite, it mostly wrote a short answer (451 of 556 rewrites under 16 words); asked to select
  numbered sentences, it picked about one from the cut and three from the record.

  | Defence (round-10 set / round 13) | 9B re-identification, sa decoys | Accuracy | vs cascade |
  |---|---|---|---|
  | None (plain payload) | 0.96 / 0.91 | 0.915 / 0.943 | – |
  | Exact-string masking (round 17) | 0.89 / 0.89 | 0.905 / 0.935 | −1.0 / −0.8 |
  | 2B rewriter (round 19) | 0.79 / 0.74 | 0.887 / 0.907 | −2.8 [−5.7, 0.0] / −3.5 [−6.0, −1.3] |
  | 2B sentence selector (round 20, exploratory: designed after round 19) | 0.84 / 0.83 | 0.807 / 0.880 | −10.8 / −6.3 |
  | Floor: questions + options only | 0.69 / 0.74 | – | – |

  The no-model string baseline on the same payloads is 0.83 / 0.60 (rewriter) and 0.82 / 0.70 (selector), so on the
  round-10 set the strongest attacker against the rewriter is the baseline (0.83), not the 9B. The rewriter sees the
  options and mostly returns its own short answer, so it is close to "send the question, the options and the local
  answer". It lowers the 9B close to the floor set by the question but costs about 3 points (non-inferiority not
  shown) and erases the gain over local on round 13; the selector is worse on both axes. No defence tested here lowers
  linkage below what the question reveals without giving up most of the cloud's benefit.
- **Presidio instead of our redactor:** leaves the surname somewhere in the record for 25% of LongHealth patients
  (ours 0%, using the gateway's own metadata) and destroys 3-5% of diagnosis and medication mentions; not adopted.

### 7. Per-patient exposure of the accurate design (review 2 R1, router bench, round 16)

Question orders matter for per-patient curves, so each patient's questions are replayed in 50 seeded orders
(`scripts/review2_cpu.py`), counting sentences and, as in the teammate's session analysis, clinical words.

| LongHealth (20 patients), share of the record sent after k questions | 1 | 3 | 5 | 10 | 20 | Whole record sent to |
|---|---:|---:|---:|---:|---:|---:|
| Round-12/13 design, sentences | 0.26 | 0.59 | 0.76 | 0.94 | 1.00 | 20/20, median first at k = 3 |
| Round-12/13 design, clinical words | 0.27 | 0.60 | 0.78 | 0.95 | 1.00 | |
| 50% fallback, sentences | 0.13 | 0.33 | 0.47 | 0.69 | 0.86 | 0/20 |
| 50% fallback, clinical words | 0.17 | 0.41 | 0.56 | 0.77 | 0.90 | |
| Bounded contrast policy (sentences; uses option text) | 0.06 | 0.16 | 0.25 | 0.40 | 0.58 | 0/20 |

**Routing does not fix coverage** (`scripts/router_bench.py`): an oracle router that escalates exactly the questions
the local model gets wrong and the de-identified record gets right reaches 0.900 on LongHealth with 49 escalations
(the current cascade: 0.845, 103) and still sends 18 of 20 patients' whole records (first at question 6). Coverage
comes from the whole-record fallback, not from routing quality.

**Second dataset, many questions per patient (round 16, pre-registered).** 943 new Synthetic Hospital questions about
100 patients, 8-10 each. Accuracy: local 0.944, cloud whole 0.948, cascade 0.960 (H28 +1.6 [+0.5, +2.8]; H29 +1.2
[−0.0, +2.4]); 82.5% answered locally, 6.9% escalated. Per patient over 50 orders: 47% of patients get their whole
de-identified record (median first at question 4 among those who get one); 0.08 / 0.21 / 0.32 of record sentences after 1 / 3 / 5 questions,
0.51 after all. Linkage after the first 1 / 3 / 5 / 10 questions in one seeded order, over the patients with a call
so far (12 / 40 / 58 / 49 patients, so a different group at each step): 9B among ten hard negatives 0.83 / 0.95 / 0.97
/ 0.98; string attacker over the full registry 0.51 / 0.75 / 0.79 / 0.85. We detected no diagnosis-category signal in
the per-patient counts of calls and escalations (2 and 1 of 17 categories beyond a 5% permutation null; 100
patients).

## Where the ideas come from, and related work

The LongHealth setup, prompt, BM25 cut, evidence-recall measure and document orders come from Ishaan's earlier studies
(ported unchanged); the agree-or-escalate mechanism is a variant of his policy "cut, escalate on disagreement".
Searching with the two disputed answers follows Anivarth's proposed contrast design. Model cascades with agreement or
consistency checks are established (FrugalGPT, arXiv 2305.05176; AutoMix, 2310.12963; answer-consistency cascades,
2310.03094), as are confidence and learned routing (2404.10136; RouteLLM, 2406.18665), disagreement-guided
weak-to-strong routing (2610.22245), and harm-aware cascades (2609.07786). Searching with model-written answers
follows HyDE (2212.10496) and Query2doc (2303.07678). Privacy-conscious delegation rewrites or redacts queries
(PAPILLON, 2410.17127; HaS, 2309.03057; contextual-integrity rewriting, 2606.04067). The contribution here is the
per-patient, identifier-level evaluation of such gateways and the evidence that cut-based disclosure does not prevent
patient identification; the cascade components are not new.

## Limitations

- **Multiple choice only.** The earlier bounded policy's contrast query used option text (the gold option was in it
  for 59-78% of escalated questions; review F1); the round-12/13 design uses none in retrieval, but every question is
  still a five-way choice and the options are sent with it, which feeds the linkage results. No part of the pipeline
  has been shown to work with free-text questions.
- **Not a privacy defence.** Without redaction, names and diagnoses reach the provider under every policy that calls
  the cloud. Redacting known identifiers (round 12) removes the patient's name and birth date at almost no accuracy
  cost, but clinical facts and any identifiers not known to the gateway still go out; the de-identify-then-send
  baseline costs 3 points on LongHealth and nothing on Synthetic Hospital.
- **Model choice (M2).** The "cloud" 9B runs on the same cluster; a hospital with this hardware would not need a
  gateway for it. The local model was changed from a 4B to a 2B after the 4B alone matched the best 10% cut, which
  favours the gateway. No frontier model or stronger local model was tested.
- **Synthetic data and generated questions.** Synthetic Hospital "first documented" labels come from the benchmark's
  ground truth; the diagnosis is named verbatim in an earlier encounter for about 6% (cc-dx) and 9% (date) of items,
  and dropping those leaves the gains unchanged (review 2 R5).
- **Attacker setting.** The linkage attacker holds a registry of all 1,268 patients with diagnosis names; this is
  small and favours the attacker (a real registry has more look-alikes), and with category-level knowledge linkage
  mostly disappears. The 9B attacker is the same model as the stand-in provider.
- **Statistics and process.** LongHealth has only 20 patient clusters. Sixteen adaptive rounds ran within about two
  days with self-timestamped pre-registrations (git history of `docs/prereg_draft_retrieval.md`). Confirmatory on data
  not used before: rounds 6 and 10 (new patients), 13 and 16 (new questions; the patients' other questions were used
  earlier). Everything else is exploratory. Round 9 was an offline analysis folded into round 8.
- **No cost or latency measurement.** The local model reads the whole record (up to about 13.5k tokens) for every
  question and the cloud is called up to twice.

## Answers to the reviewer's questions

1. Round 9 was the per-patient budget analysis planned as a separate CPU step; it was done inside round 8's evaluation.
2. Not yet run with free-text questions (see Limitations).
3. The 9B is a stand-in; we expect a larger local–cloud gap with a frontier model, which would raise escalation rates.
4. See the threat model; sentence share is retained only as a secondary measure.
5. From the benchmark's `first_encounter_date` ground truth, not from text matching.
6. Yes: the round-8 table reported the better of the 10% and 20% variants per dataset after seeing results. The fixed
   20% policy gives 0.838 at 58% on LongHealth order 0 (now reported).
7. After: the 2B replaced the 4B once the 4B alone matched the best 10% cut.

## Appendix: accuracy of the bounded policy

| Evaluation | Local | Bounded | Cloud reads everything | Bounded − local [95% CI] | Holm-adjusted p |
|---|---:|---:|---:|---|---:|
| Synthetic Hospital, 230 fresh patients (round 10, confirmatory H15) | 0.835 | 0.870 | 0.938 | +3.5 [+0.5, +6.6] | 0.043 |
| Synthetic Hospital, round 6 set (exploratory) | 0.812 | 0.870 | 0.938 | +5.75 [+2.3, +9.1] | 0.006 |
| LongHealth order 0 (development data) | 0.777 | 0.838 | 0.850 | +6.0 [+1.75, +10.25] | 0.031 |
| LongHealth order 1 (robustness, H16) | 0.782 | 0.850 | 0.850 | +6.75 [+3.5, +10.25] | 0.006 |
| LongHealth order 2 (robustness, H16) | 0.790 | 0.860 | 0.858 | +7.0 [+4.25, +9.75] | 0.001 |

The bounded policy's LongHealth accuracy is close to the cloud reading everything, but non-inferiority at a 3-point
margin was not pre-registered for these rounds and is not shown in order 1 (difference 0.0, interval [−3.25, +3.25]).
LongHealth rounds reuse the 400 questions on which the design was developed; they test robustness to document order
(which changes only the local model's reading, not the BM25 cut), not new questions.

**By question type (Synthetic Hospital).** All of the bounded policy's gain comes from date questions (local 0.667-0.700
→ bounded 0.833-0.853). On "which condition" questions the bounded policy is *worse* than local (0.880-0.892 vs
0.900-0.916), and a no-model baseline that picks the only option appearing verbatim in the record, else the local
answer, scores 0.904-0.928: our question generator draws distractors that never appear in the record, so these items
can be solved by string matching.
