# MAI-DxO: Sequential Diagnosis with Language Models

- Citation: Nori H, Daswani M, Kelly C, Lundberg S, et al. (Microsoft AI). arXiv:2506.22405, v1 27 Jun 2025, v2 2 Jul 2025. https://arxiv.org/abs/2506.22405 and https://arxiv.org/pdf/2506.22405
- Later peer-reviewed version: Science, DOI 10.1126/science.aeh7930, published 22 Oct 2026 according to the SDBench site. Not read, because science.org returned HTTP 403. Its figures appear only in the follow-up note, from secondary coverage.
- Full text: yes, the arXiv v2 PDF (31 pages with appendices), extracted with pdftotext. Figures 7 and 8 were rendered and read from their labels, so those values are chart reads. Figure 9 was not read.

## Problem and main claim

Static NEJM clinicopathological conference (CPC) benchmarks give the full case upfront and score a top-k differential, which assumes complete information. SDBench makes the agent ask questions, order tests, and commit to a diagnosis while a cost meter runs. MAI-DxO is a prompting and orchestration layer in which one LLM plays a five-role virtual panel. The abstract says that with o3 it "achieves 80% diagnostic accuracy, four times higher than the 20% average of generalist physicians", at about 70% lower diagnostic cost than off-the-shelf o3. The paper claims the gains hold across six model families.

## Setup

- Cases: 304 NEJM Case Challenge cases published 2017 to 2025, each opened with a two or three sentence abstract (Sections 2 and 3).
- Gatekeeper: o4-mini with the full case file, including the final diagnosis, under physician-written rules. It withholds imaging until ordered, refuses diagnostic impressions, and returns synthetic but consistent findings for tests the case does not describe. Physicians reviewed 508 responses, flagged 8, and none were judged to leak the diagnosis (Section 2).
- Judge: o3 with a five-point rubric; 4 or 5 counts as correct. Cohen's kappa against physicians was 0.70 on 56 MAI-Dx diagnoses and 0.87 on 56 human diagnoses. Physicians judged the judge too strict in four of five disagreements (Section 2).
- Cost: $300 per physician visit. Test requests were mapped to CPT codes by an LLM (over 98% matched) and priced from a 2023 price table of a large US health system (Section 2).
- Splits: 248 validation cases, and the 56 most recent (2024 to 2025) held out as the test set (Section 3).
- Physicians: 21 US or UK clinicians, told not to use search or LLMs, who made 764 diagnoses on the 56 test cases (Sections 3.3 and 4).

## Method

Five roles run in one model through a "Chain of Debate" that ends in ask, test, or diagnose (Section 3.2).

- Dr. Hypothesis keeps the top three differentials and updates probabilities after each finding.
- Dr. Test-Chooser proposes up to three tests per round that best separate the leading hypotheses.
- Dr. Challenger argues against the leading diagnosis and proposes tests that could falsify it.
- Dr. Stewardship asks for cheaper equivalent information and vetoes low-yield expensive tests.
- Dr. Checklist checks that test names are valid and the panel is consistent.

An optional budget tracker is a separate model call that estimates cumulative cost and can cancel tests. Variants are Instant Answer, Question Only, Budgeted, Unconstrained Budget, and Ensemble, where independent runs feed an aggregator and costs are summed across runs, duplicates included. Batch mode caps each turn at 5 questions and 3 tests (Appendix A). It was developed on GPT-4.1 and runs other models with the same orchestration structure.

## Results

Numbers are from arXiv v2 unless marked.

- Off-the-shelf o3, baseline prompt: 78.6% at $7,850 per case (Section 4).
- MAI-DxO without budget, o3: 81.9% at $4,735 (Section 4).
- MAI-DxO low-cost configuration, o3: 79.9% at $2,396 (Section 4). The Introduction gives $2,397 for the same result.
- MAI-DxO ensemble, o3: 85.5% at $7,184 (Section 4).
- GPT-4o baseline: 49.3% at $2,745 (Introduction). Physicians: 19.9% at $2,963 (Section 4). The best single physician, at 41%, was beaten by GPT-4o on both axes.
- Figure 8, no-budget MAI-DxO, baseline to MAI-DxO, read from labels: Claude-4-Sonnet 63.2 to 72.4; Claude-4-Opus 68.4 to 83.2; Gemini-2.5-Flash 56.2 to 68.4; Gemini-2.5-Pro 68.8 to 78.6; GPT-4.1 61.8 to 72.0; o4-mini 69.4 to 72.0; o3 78.6 to 81.9; Grok-3 59.9 to 75.7; Llama-4-Maverick 53.6 to 69.1; DeepSeek-R1 47.4 to 65.5. The mean gain is about 11 points, matching the Introduction (my calculation).
- Significance: one-sided paired permutation test, 10,000 resamples. Accuracy gains were significant (p below 0.005) for all models except o3 and o4-mini, which had significant cost reductions (Section 4).
- Derived: $7,850 to $2,397 is a 69.5% cut (abstract: 70%).
- Batch versus single turn, test set, o3: both 83.9% accuracy; $5,084 (batch) and $3,991 (single) per case (Appendix A).
- Worked example: hand-sanitizer ingestion. o3 ordered imaging and EEG and was wrong at $3,431. MAI-DxO asked about the ingestion first and was right at $795 (Section 4).
- Role ablation: none. Credit for Dr. Hypothesis and Dr. Challenger rests on manual inspection of disagreement cases (Section 4).

## Data and code availability

No code or data release in the arXiv version. The authors say they are "actively working with partners to explore the potential to release SDBench as a public benchmark." The cases are NEJM content, licensed through NEJM.

## Limitations

Stated (Section 5.3): cases are hard and curated, with no healthy patients, so false positive rates were not measured. Costs are first-order US test prices and omit invasiveness, delay, and physician time. Physicians were generalists without search. The authors do not claim clinical efficacy.

Observed:
- The headline mixes sets. AI agents were scored on all 304 cases, including the 248 validation cases used during design, while physicians were scored on the 56 test cases (Section 4, text before Figure 7).
- The judge and the best orchestrated configuration are both o3.
- The test set has 56 cases. No confidence intervals are reported, and the text does not say which cases the permutation test used.
- $2,396 (Section 4) and $2,397 (Introduction) are given for one configuration.
- Synthetic gatekeeper findings were spot-checked, but their effect on accuracy was never measured.
- The "$0.15 per case" inference cost (Section 4) ignores latency and panel call volume.

## Relevance to our project

- Gatekeeper pattern: answer the specific query, refuse vague ones, never hint. This maps to our full, redacted, and minimized levels, with disclosure decided per query. The paper has no leakage measurement for it.
- Cost as a routing term: the Stewardship move, asking before paying for a test, maps to trying a cheap model or minimal disclosure first and escalating on need. Report each policy on an accuracy-cost frontier with several operating points, as Figure 7 does, with local-only and frontier-only arms.
- Benchmark habits worth copying: a hidden most-recent test split against memorization, and a judge checked against physicians with kappa reported.
- Warnings: the paper does not isolate the value of five roles, so we should ablate our own router components rather than copy the panel. Gains were largest for weaker models (Figure 8), which does not show orchestration fixes a weak model. A minimized request sees less information, so accuracy can drop in ways a cost model misses. Synthetic fill for missing data must not carry over. The cases are rare and severe, so false alarm rates on routine notes need their own measurement.
