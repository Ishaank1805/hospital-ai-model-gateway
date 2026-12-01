# Review: "Local–cloud disclosure gateway on long clinical records"

Reviewed at commit 85e9665 (branch `vikesh/exp/lh-disclosure-review`). I read the report, the full pre-registration and its git history, the evaluation code, and the raw answer files. I re-ran the committed evaluators and wrote independent checks; scripts are in `/tmp/rv/s/`.

## 1. Summary of claims

A hospital runs a small local model (Qwen3.5-2B) and can call a larger "cloud" model (Qwen3.5-9B). The paper asks how much of each patient's record must leave the hospital to get the cloud model's accuracy. Evidence comes from LongHealth task 1 (400 five-option questions, 20 fictional patients) and from template questions generated from Synthetic Hospital v1.3. The claims:

1. BM25 cuts searched with the question plus the local model's free-text candidate answers beat question-only cuts (+16.3 pts at 10%). A context-preserving cut adds +6.3 pts.
2. An agreement cascade (cloud answers a 5% cut, escalate to the whole record on disagreement) is non-inferior to sending everything, on both datasets. A local-confidence gate (τ = 0.95) in front of it cuts per-question disclosure further. This was confirmed on 275 fresh Synthetic Hospital patients (round 6).
3. The main conceptual claim: if disclosure is counted per patient over all of their questions, the confirmed policy sends 100% of every LongHealth record. Per-question averages hide this.
4. A "bounded" policy that escalates to a 20% cut searched with the text of the two disputed answers ("contrast") and never sends a whole record beats the local model on 230 fresh Synthetic Hospital patients (+3.5 pts, 12% per patient, round 10). On LongHealth it matches the cloud in two more document orders while sending 57-58% of each record (round 11).
5. Per-patient date shifting costs no accuracy (round 7).

## 2. Verification

| Claim | Recomputed | Result | Confirmatory? |
|---|---|---|---|
| H1, draft vs question cut | `main/summary.json`: C-draft@10% 0.7475, C-q@10% 0.585 | Reproduces +16.25 | Yes (pre-registered, first use of data) |
| H6/H8 cascade non-inferior | Summaries for round 3 and 4 | Reproduce | H6 rule chosen on round-2 data with the 4B; the 2B outputs are new. H8 is clean |
| H11, round 6 | `round6-eval.json` | 0.9325 vs 0.9375, −0.005 [−0.0186, +0.0079]; words −13.0 and −15.1 pts. Reproduces | Yes |
| H12, round 7 | `round7-eval.json` | −0.5 [−1.75, +1.0] and +0.25 [0.0, +0.79]. Reproduces | Yes. The results never went into the prereg file |
| Round 8 table | `round8-eval.json` | Numbers reproduce. The LongHealth row (0.843, 44%) is the contrast 10% variant. The Synthetic Hospital row (0.870, 11%) is contrast 20%. The best variant was picked per dataset and the report does not say so. The policy fixed for rounds 10-11 (contrast 20%) gives 0.8375 at 58% on LongHealth order 0 | Exploratory, stated |
| H15, round 10 | Re-ran `bounded_eval.py fresh2`, plus my own scorer and bootstrap (2,000 resamples, different seed) | 0.835 / 0.870 / 0.938, +0.035 [+0.0049, +0.0658]. Reproduces exactly. My bootstrap gives [+0.0025, +0.066] | Yes, fresh patients. The lower bound is 0.25-0.5 pts from zero |
| H16, round 11 | Re-ran `bounded_eval.py orders` | Order 1: +6.75 [+3.5, +10.25], policy − cloud 0.0 [−3.25, +3.25], 58%. Order 2: +7.0, 57%. Reproduces | H16 (vs local) was pre-registered. "Matches the cloud" was not |
| Per-patient accounting | `per-patient-disclosure.json`, round 8 eval | 100% of every LongHealth patient; 34% of round-6 patients fully exposed. Reproduces | Exploratory, stated |

The pre-registration is append-only: across all 14 commits that touch it, no line was ever removed. Each round's hypotheses were committed before its result-carrying commit. This is good practice. But commit timestamps are self-asserted. All eleven rounds ran within about 24 hours on the same 400 LongHealth questions, with designs adapted after each round. There is no externally timestamped registration. Round 9 is missing from the record with no explanation.

## 3. Strengths

- The per-patient accounting is the paper's real contribution. It is simple and correct, and it overturns the authors' own earlier headline (round 6). Reporting it against their own confirmed result is honest and worth publishing.
- Strong reproducibility. Every reported number I checked reproduces from committed raw outputs with the committed evaluators. Prompts' keys, letter probabilities and token counts are logged.
- Patient-cluster bootstrap, paired comparisons, non-inferiority margins stated in advance, and fresh-patient confirmation rounds (6 and 10) are better hygiene than most papers in this area.
- Failed or null hypotheses (H2, H5, H9, H10 on Synthetic Hospital, H13 on LongHealth, H14) are reported, not dropped.

## 4. Weaknesses

### Fatal (for a main-track venue)

F1. The bounded policy feeds the benchmark's answer options into retrieval, which the study's own motivation rules out. The prereg opens with "Real clinical questions have no options", and C-opts is labelled "not deployable". The contrast query in rounds 8-11 is the question plus the option text of the two disputed letters (`scripts/round8.py`, `option_text`). On escalated questions the gold option's text is in the query in 59/85 cases (round 10), 78/97 (order 1) and 70/96 (order 2). So the headline bounded result rests on partial gold-option retrieval, the C-opts condition the paper set out to replace. Beyond retrieval, every local and cloud answer is a five-way multiple-choice pick. None of the pipeline has been shown to work on open questions.
Fix: run the contrast query from the two models' free-text answers, generated without options. Score with exact match or a pre-registered judge against gold free text. Use LongHealth's gold answer strings, and gold names and dates for Synthetic Hospital. Pass: the bounded free-text policy beats local free-text with a lower bound above 0 on fresh Synthetic Hospital patients. Also report C-opts@20% on the same escalated items as an upper reference.

F2. The disclosure metric does not measure privacy, and identifiers leak. The metric is the share of distinct record sentences sent. It is not the word share used in rounds 1-6, and the report calls both "share of the record". Question and option text is excluded, though it goes out on 43-55% of questions. In Synthetic Hospital date questions, the question text itself names the diagnosis. In presence questions, the five options name the diagnosis with a one-in-five prior. I checked what the bounded policy sends on LongHealth order 1: the patient's surname reaches the cloud for 20/20 patients, and the birth date in dd.mm.yyyy form for at least 10/20 (I checked one format only). "No patient fully exposed" is the paper's central selling point, and it co-exists with sending direct identifiers for every patient. No threat model is stated: who the adversary is, what counts as harm, whether linkage across calls is assumed.
Fix: state a threat model, for example an honest-but-curious provider that logs and links all calls for one patient. Report, per patient, the HIPAA Safe Harbor identifiers sent (names, dates, ages over 89, record numbers), counted with an off-the-shelf de-identifier as detector. Count the question and option tokens in the disclosure totals. Report a sensitive-fact measure: the share of the patient's gold diagnoses whose names reach the cloud through the payload, the question or the options. The per-patient curve should plot accuracy against these measures, not only sentence share.

### Major

M1. The de-identify-then-send baseline is missing. It is the obvious deployment alternative: de-identify the whole record locally, shift dates, and send it to the cloud. The authors already show date shifting costs about 0 to −2 pts. Tools exist: Philter, Microsoft Presidio, or a local LLM rewrite as in PAPILLON (arXiv 2410.17127) or HaS (arXiv 2309.03057). Run the cloud on de-identified whole records and on de-identified bounded cuts. Report accuracy and residual identifiers. If de-identified whole records reach about 0.85 on LongHealth with zero residual identifiers, the bounded policy's reason to exist is gone.

M2. The "cloud" model is not a cloud model, and the local model was weakened after the fact. The 9B ran on the hospital's own four 2080 Ti cards. The premise that the hospital cannot run the stronger model is false in the authors' own setup. Round 3 swapped the 4B local model (0.812, only 3.8 pts below the cloud) for a 2B "leaving the gateway little to add". With the 4B, C-draft@10% (0.7475) was 6.5 pts *below* the local model alone. The gains therefore hold only in a regime chosen to make the gateway look useful.
Fix: repeat round 10 with at least one frontier API model as the cloud, on Synthetic Hospital only because it is public and synthetic, and with the 4B and a 7-8B local model. Report the share of the local-cloud gap closed as a function of local model size. Pass: the bounded policy keeps a positive lower bound over local with a realistic cloud model and with the strongest local model the hospital can run.

M3. Synthetic Hospital presence questions are solvable by string matching, and the bounded policy makes them worse. By construction (`scripts/sh_items.py`), distractors never appear in the record text. On the round-10 set, picking the single option that appears verbatim answers 171/250 presence questions with zero errors and abstains on 79. "String match, else the local answer" scores 232/250 = 0.928 with nothing sent, against local 0.916, bounded policy 0.892 and cloud whole 0.956. The bounded policy *lowers* presence accuracy by 2.4 pts against local. All of H15's gain comes from the 150 date questions (local 0.700, policy 0.833). Also, the verbatim first-mention date equals the gold "first documented" date on only 6 of the 102 date items where the name appears verbatim. That needs an audit of what the date label means.
Fix: replace the absent-from-text distractor rule with distractors that do appear in the record, such as resolved or ruled-out conditions or family history. Report results per question type with per-type intervals. Add the string-match baseline to every Synthetic Hospital table.

M4. Over-claims in rounds 8 and 11. "Matches the cloud reading everything" for order 1 has a lower bound of −3.25 pts. That fails the authors' own pre-registered non-inferiority margin of −3 pts (H2/H6/H8). The claim was not pre-registered for round 11. Round 11 reuses the 400 LongHealth questions on which the cascade rule, τ and the contrast design were all developed (rounds 1-8), so it is not a confirmation. Changing document order also barely tests anything: BM25 sentence ranking does not depend on document order, so only the local model's whole-record reading changes. The round-8 table mixes the 10% and 20% contrast variants (see section 2).
Fix: rewrite the round-11 claim as "non-inferiority not shown in order 1 at the 3-pt margin". Label round 11 as a robustness check on development data. Report the fixed 20% policy on order 0 in the round-8 table.

M5. Per-patient disclosure depends on how many questions a patient gets, and the paper hides that. Synthetic Hospital rounds average 1.5-1.7 questions per patient, so 11-12% per patient is mostly an artifact of few questions. LongHealth, at 20 questions per patient, reaches 57-58% even under the bounded policy. A hospital stay generates far more than 20 questions.
Fix: plot mean cumulative per-patient share against question index k = 1..20 on LongHealth, for each policy, with patient-bootstrap bands. Fit or extrapolate the curve to k = 50 and 100, using repeated questions or paraphrases if needed. Report the k at which each policy crosses 50% and 90%. A per-patient budget that actually binds (H14 failed at 30%) is the real design question. Report the accuracy-budget frontier at budgets 10-90%.

M6. Statistics. LongHealth has 20 clusters, so percentile cluster bootstrap intervals will under-cover. Sixteen hypotheses ran over eleven adaptive rounds with no multiplicity control. The one fresh-data confirmation of the bounded policy (H15) has a lower bound of +0.5 pts with the authors' seed and +0.25 with mine.
Fix: use a patient-level sign-flip permutation test or a wild cluster bootstrap for LongHealth. Report Holm-adjusted p-values over the confirmatory family (H1, H6, H8, H11, H12, H15). Run a second fresh Synthetic Hospital confirmation of the bounded policy on unused patients with more questions, sized for 80% power at the observed +3.5 pts.

M7. Novelty against prior work is thin and the related work is thin. Agreement cascades are FrugalGPT (arXiv 2305.05176), AutoMix (arXiv 2310.12963) and answer-consistency cascades (Yue et al., arXiv 2310.03094). Confidence gating is standard (Gupta et al., arXiv 2404.10136; RouteLLM, arXiv 2406.18665). Searching with model-drafted answers is HyDE (arXiv 2212.10496) and Query2doc (arXiv 2303.07678). The report itself credits the setup, prompt, cut, evidence recall and document orders to a teammate (Ishaan), the cascade to his policy P5, and the contrast design to another teammate (Anivarth), whose pilot found +4 pts. The new parts are the per-patient accounting, the bounded variant and the context-preserving cut. The cited arXiv IDs 2610.22245, 2609.07786, 2606.04067 and 2611.13233 are recent and I could not check them; the paper must say how it differs from each.
Fix: a related-work section that positions each component against the papers above. Reframe the contribution around per-patient accounting and an honest privacy evaluation.

### Minor

- Cost and latency are not reported. The local model reads the full record (up to about 13.5k tokens) and writes a draft for every question. The cloud is called up to twice. Report tokens, wall-clock time and the cost per question for each policy.
- Unparsed answers (2-4 per 400) are scored as wrong without being reported.
- The fp16 equivalence for the 9B on whole records was never checked (amendment 3). The report's "identical wherever both fit" is accurate but should state this gap.
- Date shifting with one offset per patient that keeps intervals is a weak defence. Offsets can be recovered from anchored events, and unshifted ages leak. The Synthetic Hospital encounter dates I saw all fall on the 15th. Say this, and do not call date shifting a privacy result.
- Rounds 7, 10 and 11 have no results section in the prereg file. Round 9 is missing.
- The Synthetic Hospital DB is read from a scratch path. Give public download and checksum instructions.
- I did not check that the figure matches its data file.

## 5. Questions for the authors

1. What happened to round 9?
2. How do the bounded policy and the contrast query work with free-text questions, and have you run them?
3. Why did you call a model that runs on the hospital's own GPUs "cloud"? What gap would you expect with a frontier API model?
4. What adversary do you defend against, and why is sentence share the right measure of harm when names and birth dates are sent?
5. How was the "first documented" date label defined in Synthetic Hospital, given that the verbatim first mention rarely matches it?
6. Was the round-8 choice between contrast 10% and 20% made per dataset after seeing results?
7. Was the switch from the 4B to the 2B local model decided before any per-question analysis of where the 4B failed?

## 6. Scores

Main track (NeurIPS/ACL): reject, 3/10, confidence 4/5. The engineering is careful and reproducible. But the deployable claim rests on option-text retrieval (F1), the privacy measure does not measure privacy (F2), and the setting does not match the stated premise (M2). The minimum to reach borderline: free-text versions of the bounded policy (F1); an identifier- and fact-level disclosure metric with a stated threat model (F2); the de-identify-then-send baseline (M1); one frontier cloud model and one stronger local model (M2); and a second fresh confirmation with corrected statistics (M6).

Workshop (ML4H, ClinicalNLP): borderline, 5/10, confidence 4/5. "Per-question disclosure averages hide full per-patient exposure" is a useful, well-supported, publishable negative result for this community. To reach accept (7): make that finding the headline, with the cumulative-disclosure-against-k curve (M5) and the identifier counts (F2). Present the bounded policy as preliminary and MCQ-only. Fix the round-8 and round-11 over-claims (M4). Add the string-match baseline and per-type results (M3).
