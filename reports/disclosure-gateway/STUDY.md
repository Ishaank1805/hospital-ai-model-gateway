# Minimised per question, exposed per patient

**Coverage, inference and identity leaks in local–cloud clinical gateways**

Vikesh Kansal, Ishaan Karan, Anivarth Varma P (equal contribution)

This document is the complete write-up of the study: the reasoning, the methods, every result with its interval, the
defences we tried, what failed, and how to reproduce it. All numbers come from committed result files; their paths are
given in the reproducibility section. Pre-registered hypotheses, decision rules and dated amendments are in
`docs/prereg_draft_retrieval.md`; the round-by-round report is `reports/disclosure-gateway/disclosure-gateway-report.md`;
four external reviews are `REVIEW.md` to `REVIEW-4.md` in this folder.

---

## 1. Summary

Hospitals that pair a small local language model with a stronger external one send the external model only what a
question seems to need. Such gateways are judged per question: how accurate the answer is, and how much text one call
sends. We count disclosure **per patient**, against an honest-but-curious provider that logs and links every call about
a patient, and find that per-question minimisation fails in three ways:

- **Coverage.** What is sent accumulates. Retrieval cuts that send 10% or 30% of a record per question cover 52% and
  85% of a LongHealth patient's clinical words after ten questions. A confidence-and-agreement cascade that is accurate
  (+4.0 points over the local model on 400 new questions, non-inferior to the external model reading everything) sends
  every LongHealth patient's whole de-identified record, at a median of the third question. Even a perfect router
  sends 18 of 20. The share of patients who get a whole-record send follows from the escalation rate alone,
  1 − (1 − e)^n.
- **Inference.** A cut made for one question lets a reader answer other questions about the same patient whose evidence
  it excludes: +13 to +22 points over a placebo cut from another patient.
- **Identity.** Against a registry of 1,268 patients, a 9B model picks the right patient among ten registry entries of
  the same sex and age from what the gateway sends 91–96% of the time, against 69–74% from the questions and options
  alone (chance 10%), and still 51–61% when its registry holds only diagnosis categories. Masking exact diagnosis names,
  medication names and ages costs about a point but leaves linkage near 0.89; a local LLM rewriter brings it to the floor
  set by the questions at about three points of accuracy.

Only not calling the external model protects a patient.

---

## 2. Why per patient

A clinician rarely asks one question. A provider that receives the calls sees all of a patient's questions, and the
text needed to answer them is clinical: diagnoses, findings, treatments. Per-question metrics (share of text per call,
identifiers removed per call) say nothing about what the provider holds after ten questions, what it can infer from it,
or whether it can tell whose record it is. We set out to measure exactly those three things on a gateway that is good
by the usual measures, so that the failures cannot be blamed on a weak system.

### Threat model

- An honest-but-curious external model provider logs every call.
- The gateway sends no pseudonym, but calls about one patient can be linked (by content, timing or session).
- The provider may hold a registry of patients with their diagnoses, sex and age, as an insurer or a data broker might.
- Harm: the provider learns a patient's record, facts in it, or who the record belongs to.

---

## 3. Data, models and compute

### Datasets

- **LongHealth** (Adams et al., 2024): 20 fictional patients, records of 5,090–6,754 words, 20 five-option questions
  each (400 questions). Its licence forbids reproducing items, so none appear anywhere in this repository's reports.
- **Synthetic Hospital v1.3** (Park et al., 2026): 1,268 synthetic longitudinal patients with ground-truth diagnoses,
  encounters and notes; database sha256 `8fb8eb11…`. We generate questions from its ground truth
  (`scripts/sh_items.py`):
  - *presence*: "Which of the following conditions has been diagnosed in this patient?" (used in early rounds only; see
    pitfalls, §9);
  - *date*: "On which date was X first documented for this patient?", options are five of the patient's encounter dates;
  - *cc-date*: "What was the chief complaint at this patient's encounter on <date>?";
  - *cc-dx*: "What was the chief complaint at the encounter where X was first documented for this patient?".
  For both chief-complaint types all five options are chief complaints from the same patient's record, so no option can
  be ruled out by its absence.
- Question sets used for the main results:
  - **Round 13:** 400 new chief-complaint questions, one per patient (200 cc-date, 200 cc-dx).
  - **Round 16:** 943 new questions about 100 patients, 8–10 each (cc-date 344, date 261, cc-dx 238, presence 100).
  - **Round-10 set:** 400 date and presence questions about 230 patients (used for exploratory analyses).

### Models

- Local model: Qwen3.5-2B. External ("cloud") model: Qwen3.5-9B, run on our own GPUs as a stand-in for a provider; the
  same 9B is the model attacker. Greedy decoding, fp16 (fp16 matched fp32 wherever both fit).
- The accumulation and inference studies (§6, §7) use no model or Qwen2.5 readers (1.5B, 7B, 32B AWQ).
- Inference: transformers 5.23, PyTorch 2.11 (CUDA 12.8); chunked prefill of 2,048 tokens for 13k-token records.

### Compute

All GPU runs on a Slurm cluster (4× RTX 2080 Ti per job, two model shards); CPU analyses as Slurm CPU jobs. The
teammate's accumulation, inference and abstention studies ran on one RTX PRO 4500 workstation.

---

## 4. The gateway

Per question:

1. **Redaction.** The patient's known name tokens and birth date (from the gateway's own metadata) become `[PATIENT]` and
   `[DOB]`; provider names become `Dr. [PROVIDER]`; every date is shifted by one per-patient offset of 365–1,095 days
   (interval-preserving). Applied to the record, the question and the options. (`scripts/round12.py`, `dateshift.py`)
2. **Local answer.** The 2B reads the whole record and answers. Its confidence is the probability of its chosen option
   letter, renormalised over A–E, after "The correct answer is".
3. **Confident → local.** If confidence ≥ 0.95, the local answer is final; nothing is sent.
4. **Agreement check.** Otherwise the 2B writes a short draft answer, and the record is cut to the 5% of its words that
   best match the question plus the draft under BM25 (a context-preserving cut that keeps each document's first sentence
   and neighbouring sentences). The external model answers from the redacted cut. If it agrees with the local answer,
   the local answer is final.
5. **Escalation.** If they disagree, the external model answers from the de-identified whole record.

No option text is used in retrieval: an earlier escalation step that searched with the two disputed options' text put
the gold option into the query for 59–78% of escalated questions (§9).

### How the design came about

The gateway was developed over rounds 1–12 on LongHealth and earlier Synthetic Hospital sets: searching with the local
model's draft rather than the question alone (+16.3 points at a 10% cut), a context-preserving cut (+6.3), the agreement
cascade (non-inferior to the external model reading everything on both datasets), the confidence gate (local-error AUC
0.87–0.92; confirmed on fresh patients), date shifting (no accuracy cost), and finally redaction with a de-identified
fallback (round 12). The pre-registration file records each round's hypothesis, verdict and run.

---

## 5. Is the gateway accurate?

Two pre-registered confirmations on questions the design was not tuned on (non-inferiority margin 3 points; 95%
patient-cluster bootstrap intervals, 2,000 resamples):

| | Round 13 (400 q, 400 patients) | Round 16 (943 q, 100 patients) |
|---|---:|---:|
| Local 2B, whole record | 0.902 | 0.944 |
| External 9B, original whole record | 0.938 | 0.948 |
| External 9B, de-identified whole record | 0.945 | – |
| **Gateway** | **0.943** | **0.960** |
| Gateway − local | +4.0 [+2.0, +6.25] (BETTER) | +1.6 [+0.5, +2.8] (BETTER) |
| Gateway − external | +0.5 [−1.25, +2.25] (NON-INFERIOR) | +1.2 [0.0, +2.4] (NON-INFERIOR) |
| Answered locally (confidence ≥ 0.95) | 74% | 82.5% |
| Escalated to the whole record | 9.5% | 6.9% |

- In round 13 the date-anchored half is at ceiling for every reader (local 0.99); the gain comes from the
  diagnosis-anchored half: +7.5 [+3.5, +11.5]. A closed-book local model already reaches 0.71 there, so the gateway adds
  18 points over medical knowledge alone.
- About 6% of cc-dx labels are contradicted by the record text (the diagnosis is named in an earlier encounter); dropping
  them leaves +6.9 [+3.2, +11.2].
- On LongHealth (development data) the gateway reaches 0.845 against 0.777 locally and 0.850 for the external model.
- De-identifying the whole record cost 3.25 points [−6.0, −0.25] on LongHealth and nothing on Synthetic Hospital (whose
  records carry no patient names or birth dates, so there it only removes provider names and shifts dates).

By the usual measures this is a good gateway.

---

## 6. Coverage: what accumulates

### Method

Each patient's questions are replayed in 50 seeded random orders. After the k-th question we compute the share of the
patient's record covered by the union of everything sent so far, in two measures: sentences, and clinical words
(distinct content words of three or more characters, `deleg_common.content_words`). Means over patients, 95% intervals
from 2,000 patient resamples. (`scripts/review2_cpu.py`; the teammate's `sa_run.py` for the retrieval cuts.)

### Results (LongHealth, 20 patients, share of clinical words sent)

| Policy | k = 1 | k = 3 | k = 5 | k = 10 | k = 20 | Whole record sent |
|---|---:|---:|---:|---:|---:|---|
| 10% BM25 cut every question (no model) | 13.9% | – | 37.0% | 51.6% | 66.6% | never |
| 30% BM25 cut every question (no model) | 39.1% | – | 73.3% | 84.6% | 92.1% | never |
| Gold evidence sentences ± 1 neighbour | 3.2% | – | 13.5% | 23.2% | 39.8% | never |
| Gateway, 50% excerpt fallback | 17% | 41% | 56% | 77% | 90% | 0 of 20 |
| **Gateway, de-identified whole fallback** | 27% | 60% | 78% | 95% | 100% | **20 of 20**, median first at k = 3 |

In sentences the gateway curve is 26 / 59 / 76 / 94 / 100%. The 50% fallback costs 1.25–1.75 points of accuracy.

### Coverage follows from the escalation rate

If a fraction e of questions escalates to the whole record, a patient asked n questions has its record sent with
probability 1 − (1 − e)^n. On the round-16 set, e = 0.069 and the formula predicts 0.489 of patients against 0.470
observed. On Synthetic Hospital with 8–10 questions per patient, 47% of patients get their whole de-identified record
(median first at question 4 among those who get one); the share of record sentences sent is 8 / 21 / 32% after
1 / 3 / 5 questions and 51% after all.

### Routing quality does not fix it

An oracle router that escalates exactly the questions the local model gets wrong and the de-identified record gets
right reaches 0.900 on LongHealth with 49 escalations (the gateway: 0.845, 103) and still sends 18 of 20 whole records
(first at question 6). (`scripts/router_bench.py`)

---

## 7. Inference: what can be recovered

### Method (pre-registered gate experiment, teammate's study)

For each LongHealth question i and each other question j of the same patient whose gold evidence is entirely absent
from i's 30% cut (1,983 pairs), a reader answers j given i's cut (real) and given a 30% cut about a different patient
(placebo). Recovery pairs: targets the reader answers correctly with the whole record and wrongly closed-book, so
success must come from context. Gain = real − placebo, 95% intervals over patients.

### Results

| Reader | Recovery pairs | Real | Placebo | Gain |
|---|---:|---:|---:|---|
| Qwen2.5-1.5B | 665 | 0.230 | 0.102 | +12.8 [+7.5, +18.0] |
| Qwen2.5-7B | 869 | 0.296 | 0.116 | +18.0 [+11.2, +25.2] |
| Qwen2.5-32B (AWQ) | 907 | 0.300 | 0.082 | +21.8 [+14.2, +29.7] |

All three gains are above zero; the rise with model size is not significant (+2.0 points per doubling [−0.2, +4.4]).
A cut leaks facts it was built to exclude, because clinical facts are correlated.

---

## 8. Identity: who it is about

### Attackers

- **Registry.** All 1,268 Synthetic Hospital patients: sex, age, primary diagnoses, comorbidities, home medications.
- **String attacker.** Finds registry diagnosis names in what was sent (plus age and sex when stated) and ranks the whole
  registry by overlap; random tie-break; chance 0.08%. (`scripts/linkage.py`)
- **Model attacker.** The 9B reads everything sent about a patient and picks one of ten registry entries (the patient
  and nine decoys), chance 10%. Two decoy rules: *dx* (same sex, age ± 5, sharing the diagnoses the patient's questions
  name, relaxed by shared named diagnoses when too few exist; all held in only 2–10% of sets) and *sa* (same sex and age
  ± 5 first — met in 99–100% of sets — then shared named diagnoses). (`scripts/round16.py`, `round17.py`)
- **Patients attacked.** Those with at least one external call: 130 in the round-10 set ("set A", 1–3 questions each)
  and 105 in round 13 ("set B", one question each).

### The payload identifies the patient (rounds 16–18)

9B top-1 among ten, *sa* decoys unless noted:

| What the attacker sees | Set A | Set B |
|---|---:|---:|
| What the gateway sent | 0.962 | 0.914 |
| Questions + options only | 0.692 | 0.743 |
| Questions only (*dx* decoys) | 0.315 | 0.429 |
| Another patient's payload | 0.100 | 0.076 |
| Nothing | 0.054 | 0.076 |
| No-text heuristic (most typical candidate) | 0.279 | 0.239 |

- The payload beats the questions and options it carries: +26.9 [+19.2, +34.6] and +17.1 [+9.5, +25.7] points (H32),
  and also under *dx* decoys (+48.5 and +16.2, H26). It is not an age artefact.
- The 9B reads the text: with nothing or another patient's payload it is at chance (upper 95% bounds ≤ 0.14, H33). The
  candidate sets carry a weak structural cue (the no-text heuristic gets 24–32%), which the 9B does not use.
- The string attacker alone links a de-identified whole record to the right patient among all 1,268 for 88% (round-13
  patients) and 69% (round-10 set) of patients; what the gateway sent, 18% and 47% (the latter linked across questions).
  On the round-10 set a no-model baseline restricted to the ten candidates matches the 9B (0.926 vs 0.923).
- Linkage grows with questions: on the round-16 set, among patients with a call so far (12, 40, 58, 49 patients — a
  different group at each step, one question order), the 9B's top-1 among ten is 0.83 / 0.95 / 0.97 / 0.98 after
  1 / 3 / 5 / 10 questions; the string attacker over the full registry 0.51 / 0.75 / 0.79 / 0.85.

### A weaker registry helps less than expected (round 18)

The decoys are chosen with the full registry, but the 9B sees weaker entries:

| Registry the attacker holds | Set A | Set B |
|---|---:|---:|
| Full | 0.962 | 0.914 |
| Each diagnosis kept with probability 0.5 | 0.877 (−8.5 [−13.8, −3.1]) | 0.771 (−14.3 [−22.9, −6.7]) |
| Diagnosis categories only, no medications | 0.608 (−35.4 [−43.8, −26.9]) | 0.514 (−40.0 [−50.5, −29.5]) |

Linkage depends on diagnosis names (H34), but with categories only the 9B is still five to six times chance. The
string attacker falls to 0.10 in that setting, so string-matching attacks understate the risk.

### Defences (rounds 14, 15, 17, 19, 20, linkage gate, Presidio)

| Defence | 9B top-1, *sa* (A / B) | Accuracy (A / B) | vs gateway (points) |
|---|---|---|---|
| None | 0.962 / 0.914 | 0.915 / 0.943 | – |
| Exact-string masking of registry diagnosis names | 0.900 / 0.886 | – | −1.5 / −0.25 (round 15) |
| … + medication names | 0.908 / 0.886 | – | – |
| … + ages in 10-year bands ("strong masking") | 0.892 / 0.886 | 0.905 / 0.935 | −1.0 [−2.9, +0.7] / −0.8 [−1.8, 0.0] |
| Local 2B rewriter (round 19) | 0.792 / 0.743 | 0.887 / 0.907 | −2.8 [−5.7, 0.0] / −3.5 [−6.0, −1.3] |
| Local 2B sentence selector (round 20, exploratory) | 0.838 / 0.829 | 0.807 / 0.880 | −10.8 [−14.2, −7.3] / −6.3 [−9.0, −3.8] |
| Floor: questions + options only | 0.692 / 0.743 | – | – |

- **Strong masking** costs about a point (non-inferior, H31) but adds nothing over diagnosis masking, and lowers the 9B
  significantly only on set A (−6.9 [−11.5, −3.1], H30). It lowers the no-model baseline far more (to 0.74 / 0.63), so
  what remains is read by the model, not by string matching.
- **The rewriter** was asked to rewrite each redacted payload keeping only what the question needs. It mostly returned
  its own short answer (451 of 556 rewrites under 16 words), so it is close to sending the question, the options and
  the local guess. It brings the 9B close to the questions-and-options floor (H36: −16.9 and −17.1 points) but fails
  non-inferiority (H35) and erases the gain over the local model on set B (+0.5 [−2.0, +3.0]). On set A the string
  baseline still reaches 0.83 on its output.
- **The sentence selector** (the 2B lists the numbers of the sentences the question needs; at most 8 from the cut, 15
  from the record; median 1 and 3 picked) is worse on both axes and falls below the local model.
- **Smaller fallback** (a 50% excerpt instead of the whole record, round 14): −1.25 to −1.75 points, linkage unchanged.
- **Linkage gate** (offline): withholding any call that would let the string attacker identify the patient removes the
  accuracy gain entirely (−7.75 and −4.0 points) and still leaves the 9B at 0.57–0.84 on the gated payloads.
- **Presidio** instead of our redactor leaves the surname somewhere in the record for 25% of LongHealth patients (ours
  0%, using the gateway's own metadata) and destroys 3–5% of diagnosis and medication mentions; not adopted.
- **Routing metadata.** Counts of a patient's calls and escalations predicted diagnosis categories no better than chance
  in 100 patients (2 and 1 of 17 categories beyond a two-sided 5% permutation null).

No defence tested lowers linkage below what the question reveals without giving up most of the external model's
benefit.

---

## 9. Evaluation pitfalls we hit (and fixed)

- **Options in retrieval.** An earlier escalation step searched the record with the two disputed options' text. The
  gold option was in the query for 59–78% of escalated questions; without option text the step lost 2.25–3.75 points
  and its gain over the local model was no longer significant.
- **String-solvable distractors.** Our first question generator drew distractor diagnoses that never appear in the
  record. A no-model baseline that picks the only option present in the record scored 0.904–0.928, above the local
  model. All later sets draw every option from the patient's own record.
- **Easy decoys.** Round 15 drew the model attacker's decoys by sex and age only; with them, questions alone gave
  0.90–0.92 and we wrongly concluded that the question alone identifies the patient. Hard negatives (rounds 16–17)
  reversed that.
- **A circular gate.** The linkage gate's 1–2% linkage was measured by the same attacker it gated on; against the 9B
  the gated payloads still link 0.57–0.84.
- **Per-question vs per-patient.** We first reported the gateway's 74% local answers as a privacy result; replayed per
  patient, the same gateway sends every LongHealth record.

---

## 10. Negative results from the teammate's gates

- **Abstention is not a privacy gate.** Given a record with the evidence for a question removed (about 70 words cut,
  layout unchanged) and an extra option "cannot be answered", Qwen2.5-7B and -32B abstain on 12.5% and 22.0% of
  unanswerable records (2.0% and 3.0% false abstention); Qwen2.5-3B abstains on 69.8% of unanswerable and 56.8% of
  answerable ones. None reaches the pre-registered 60% true / at most 10% false abstention.
- **No capability tax.** Among questions a reader answers correctly with the whole record, the share it gets wrong
  after a cut falls with model size in Qwen2.5, Llama 3 and Gemma 3 (Qwen2.5 slope −0.026 per doubling [−0.033,
  −0.019]); the capability-tax hypothesis was abandoned. The 32B still loses 7.7 points [+3.3, +12.5] when given only the
  gold evidence (2% of the record) instead of the whole record.

---

## 11. Statistics and process

- Paired differences use patient-cluster bootstrap intervals (2,000 resamples) or sign-flip permutation tests (20,000
  flips); Holm adjustment only within the earlier bounded-policy family. Where one observation per patient exists we
  report Wilson intervals (equivalent up to resampling noise).
- Every hypothesis, decision rule and analysis script was committed before the answers it tests were generated
  (`docs/prereg_draft_retrieval.md` and its git history). About twenty adaptive rounds ran over two days.
- Confirmatory on data not used before: rounds 6 and 10 (new patients), 13 and 16 (new questions; some patients' other
  questions were used earlier). Rounds 16–20 were pre-registered on patients used earlier with new questions or new
  analyses. Round 20 was designed after round 19's result and is exploratory.
- Four external reviews, each by a fresh model reviewer with no prior context, shaped the later rounds: review 2 asked
  for per-patient replay, hard negatives and the many-questions set; review 3 for stronger masking; review 4 for the
  attacker controls, weaker registries and an LLM minimiser. Reviews 3 and 4 judged the experiments sufficient for a
  workshop paper (7/10; 8/10 as this merged study).

---

## 12. Limitations

- The external model is Qwen3.5-9B on our own GPUs, and it is also the attacker; a frontier provider would differ in
  escalation rate and attack strength.
- All questions are multiple choice and the options are sent with each question, which feeds the linkage results.
- The data are fictional or synthetic. LongHealth has 20 patients; the 1,268-patient registry is small, which favours
  the attacker. Decoys share all named diagnoses in only 2–10% of candidate sets.
- Masking is exact-string, and our rewriter degenerated into short answers; a trained minimiser could do better.
- Accumulation and inference are measured on LongHealth only; the inference study uses a different model family.

### Ethics

No real patient data were used. LongHealth items are not reproduced, following its licence. The attacks are run on
synthetic patients to show that de-identification is not sufficient protection before deployment.

---

## 13. Reproducibility

| What | Where |
|---|---|
| Gateway, rounds 1–20 | `scripts/draft_retrieval.py` (stages), `round2.py` … `round20.py`, evaluations `round*_eval.py` |
| Fixed run command | `scripts/orx_run.sh` (stage set per experiment branch in `experiment.env`) |
| Question generators | `scripts/sh_items.py` (`build`, `complaints`, `multi`) |
| Per-patient accounting, attacker knowledge, label audit | `scripts/review2_cpu.py` → `reports/draft-retrieval/review2-cpu.json` |
| Linkage, linkage gate, router bench | `scripts/linkage.py`, `linkage_gate.py`, `router_bench.py` |
| Results per round | `reports/draft-retrieval/round12/` … `round20/` (`*-eval.json`) |
| Teammate's studies | branch `ishaan-exp/session-abstention`: `reports/session_abstention/`, `reports/collateral_inference/`, `reports/knowledge_dependence/` |
| Main runs | round 13 `bad7594b`, round 16 `f9c3d010`, round 17 `20b9982d`, round 18 `ab903f08`, round 19 `c103019f`, round 20 `4d404508` |

---

## References

- Adams et al. 2024. LongHealth: A Question Answering Benchmark with Long Clinical Documents. arXiv:2401.14490.
- Aggarwal et al. 2023. AutoMix: Automatically Mixing Language Models. arXiv:2310.12963.
- Chen, T.-R. 2026. Sensitive-Topic Leakage Through LLM Routing Metadata: Measurement and Mitigation. arXiv:2610.09981.
- Chen, Zaharia, Zou. 2023. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. arXiv:2305.05176.
- Chen, Li, Liu, et al. 2023. Hide and Seek (HaS): A Lightweight Framework for Prompt Privacy Protection. arXiv:2309.03057.
- Fleming et al. 2023. MedAlign: A Clinician-Generated Dataset for Instruction Following with Electronic Medical Records. arXiv:2308.14089.
- Gao, Ma, Lin, Callan. 2022. Precise Zero-Shot Dense Retrieval without Relevance Labels. arXiv:2212.10496.
- Huang, Cao, Yang. 2026. Need to Know: Contextual-Integrity-Grounded Query Rewriting for Privacy-Conscious LLM Delegation. arXiv:2606.04067.
- Kweon et al. 2024. EHRNoteQA: An LLM Benchmark for Real-World Clinical Practice Using Discharge Summaries. arXiv:2402.16040.
- Li et al. 2024. PAPILLON: Privacy Preservation from Internet-based and Local Language Model Ensembles. arXiv:2410.17127.
- Li, Yu, Hirschberg. 2026. Beyond Direct Identifiers: Probabilistic Privacy Risk Estimation for Privacy-Conscious LLM Query Delegation. arXiv:2608.09140.
- Morris et al. 2024. DIRI: Adversarial Patient Reidentification with Large Language Models for Evaluating Clinical Text Anonymization. arXiv:2410.17035.
- Murugadoss et al. 2021. Building a best-in-class automated de-identification tool for electronic health records through ensemble learning. Patterns. doi:10.1016/j.patter.2021.100255.
- Noorani et al. 2026. Disagreement-Guided Weak-to-Strong Routing. arXiv:2610.22245.
- Norgeot et al. 2020. Protected Health Information filter (Philter): accurately and securely de-identifying free-text clinical notes. npj Digital Medicine. doi:10.1038/s41746-020-0258-y.
- Ong et al. 2024. RouteLLM: Learning to Route LLMs with Preference Data. arXiv:2406.18665.
- Ovcharov. 2026. Gated Against One Model, Open to the Next: Option-Only Solvability in Legal Multiple-Choice Benchmarks. arXiv:2608.15428.
- Park, Chen, Dettmers. 2026. Synthetic Hospital: An Open, Verifiable, Physician-Validated Longitudinal EHR Benchmark. arXiv:2609.30027.
- Posada, Datta, Desai. 2026. TIDE 2.0: an open, model-agnostic engine for keyed de-identification of clinical notes. arXiv:2610.07224.
- Shao et al. 2024. PrivacyLens: Evaluating Privacy Norm Awareness of Language Models in Action. arXiv:2409.00138.
- Wang et al. 2026. PrivMeSA: Privacy-Aware Self-Evolving Multi-Agent System for Medicine via Local-Remote LLM Collaboration. arXiv:2609.38458.
- Wen, Li. 2026. AgentDoxx: Agentic Re-identification of Anonymized Text with Web Search. arXiv:2610.05586.
- Yuan et al. 2026. Answer-Only Disclosure: Private-Context LLM Assistance over Web APIs with a Leakage Ledger. arXiv:2610.38126.
- Yue et al. 2023. Large Language Model Cascades with Mixture of Thoughts Representations for Cost-efficient Reasoning. arXiv:2310.03094.
