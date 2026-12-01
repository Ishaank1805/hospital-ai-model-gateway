# MedHELM: Holistic Evaluation of Large Language Models for Medical Tasks

- Citation: Suhana Bedi, Hejie Cui, Miguel Fuentes, ..., Nigam H. Shah (Stanford University School of Medicine, Stanford Health Care, CRFM, with Microsoft authors). Preprint, no venue. arXiv:2505.23802v2 [cs.CL], 2 Jun 2025 (v1 26 May 2025). URLs: https://arxiv.org/abs/2505.23802 and https://arxiv.org/html/2505.23802v2
- Full text read: yes. I read the arXiv HTML main text (Sections 1 to 4), Appendices A to G, and the start and end of the reference list. I did not check each reference entry. Related pages are covered under Data and code availability.

## Problem and main claim

Medical LLM benchmarks mostly use exam questions and synthetic vignettes. The authors cite Bedi et al. (2025) for two gaps: about 5% of LLM evaluations use real EHR data, and about 64% cover licensing exams and diagnosis. They build a clinician-validated taxonomy, a 35-benchmark suite covering all 22 subcategories, an LLM-jury scorer for open-ended tasks, and a cost analysis. Claim: reasoning models rank highest on win rate (DeepSeek R1, o3-mini), and Claude 3.5 Sonnet is close at lower cost.

## Setup

- Taxonomy (Section 2.1, Appendix A): 5 categories, 22 subcategories, 121 tasks, validated by 29 clinicians. The 96.7% category-matching agreement was measured on an earlier 21-subcategory draft.
- Benchmarks (Section 2.2, Table 7): 35 total (17 existing, 5 reformulated, 13 new). Access: 14 public, 7 gated, 14 private.
- Models (Table 1): nine frontier models, listed in the results table below.
- Decoding (Section 4.3.1): temperature 0 for all models, run on what the paper calls a PHI-compliant cluster.
- Scoring: exact match for closed-ended tasks, micro-F1 for ICD-10 coding, and a three-judge LLM jury for open-ended tasks (GPT-4o, Claude 3.7 Sonnet, Llama 3.3 70B). Each judge gives 1 to 5 on Accuracy, Completeness, and Clarity. The score is the mean of nine ratings.

## Method

Win rate (Table 1): per benchmark, a model wins over a rival if its normalized score is at least the rival's. Wins are averaged over pairings. Macro-average is the unweighted mean over 35 benchmarks.

Jury validation (Table 2): 31 ACI-Bench and 25 MEDIQA-QA outputs, rated by 20 clinicians. Agreement is ICC(3,k) after per-rater z-scoring, with bootstrap CIs.

Cost (Tables 3 and 9): input tokens plus maximum output tokens, at list prices "as of 05/12/2025". The paper calls this an upper bound.

## Results

Table 1 (win rate, macro-average): DeepSeek R1 0.66, 0.75; o3-mini 0.64, 0.77; Claude 3.7 Sonnet 0.64, 0.73; Claude 3.5 Sonnet 0.63, 0.73; GPT-4o 0.57, 0.73; Gemini 2.0 Flash 0.42, 0.70; GPT-4o mini 0.39, 0.71; Llama 3.3 70B 0.30, 0.69; Gemini 1.5 Pro 0.24, 0.67.

Category ranges (Section 2.3.1): Clinical Note Generation 0.74 to 0.85; Patient Communication and Education 0.76 to 0.89; Medical Research Assistance 0.65 to 0.75; Clinical Decision Support 0.61 to 0.76; Administration and Workflow 0.53 to 0.63.

Table 2 (ICC, combined): LLM jury 0.474 (0.100, 0.690); ROUGE-L 0.361 (0, 0.630); BERTScore-F 0.441 (0.050, 0.670); clinician-clinician 0.426 (0.295, 0.585). ACI-Bench: jury 0.305, ROUGE-L 0.445, clinician 0.458. MEDIQA: jury 0.625, ROUGE-L 0.343, BERTScore-F 0.668, clinician 0.520.

Table 3 (estimated USD, 35 benchmarks plus jury): Claude 3.5 Sonnet 1,570.88; Claude 3.7 Sonnet 1,536.64; DeepSeek R1 1,806.17; o3-mini 1,722.04; GPT-4o 1,413.19; Gemini 1.5 Pro 1,131.06; Llama 3.3 939.58; Gemini 2.0 Flash 814.77; GPT-4o mini 804.74.

Observed:
- The abstract says Claude 3.5 Sonnet has "40% lower estimated computational cost". Table 3 gives 13.0% lower than DeepSeek R1 and 8.8% lower than o3-mini.
- Table 1's caption defines a win as superior on "all 35 benchmarks". Section 4.3.2 defines it per benchmark, as at least the rival's score.
- The paper says the MDE values "support that the differences ... are significant". MDE is a detectable effect size, not a test of differences. No pairwise tests are reported.

## Data and code availability

The paper says 14 datasets are not publicly released (footnote 1). Table 7 gives 21 that are not public (14 private, 7 gated), so the footnote is inconsistent with the table (observed). Code: https://github.com/stanford-crfm/helm. Docs: https://crfm-helm.readthedocs.io/en/latest/medhelm/. Leaderboard: https://crfm.stanford.edu/helm/medhelm/v2.0.0/.

Raw results (checked over HTTP, 2026-10-28):
- Bucket: gs://crfm-helm-public/medhelm/benchmark_output/ (no login). Listing: https://storage.googleapis.com/storage/v1/b/crfm-helm-public/o?prefix=medhelm/benchmark_output/runs/&delimiter=/
- Releases: releases/v1.0.0 (summary date 2025-02-28), v2.0.0 (2025-06-02), v3.0.0 (2025-10-09), v4.0.0 (2026-01-19). releases/v5.0.0 is absent. Each release holds summary.json, costs.json (empty in v2.0.0), groups.json, groups/json, and groups/latex.
- Runs: runs/v1.0.0 (201 folders), v2.0.0 (468), v3.0.0 (486), v4.0.0 (703). v2.0.0 has the paper's nine models. v4.0.0 adds GPT-5, GPT-5 mini, o4-mini, and Gemini 2.5 Pro preview.
- Download (CRFM docs, https://crfm-helm.readthedocs.io/en/latest/downloading_raw_results/): `gcloud storage rsync -r gs://crfm-helm-public/medhelm/benchmark_output ./benchmark_output`, then `helm-server --release v2.0.0`.
- Folder names encode scenario, arguments, model, and deployment. Some include internal paths such as `data_path:_share_pi_nigam_...` (observed).
- Per-instance fields. instances.json: id, input.text, references (output.text, tags), split, extra_data. display_predictions.json: instance_id, train_trial_index, predicted_text, mapped_output, base64_images, stats (exact_match, inference_runtime, num_output_tokens, num_prompt_tokens, prompt_truncated). per_instance_stats.json: instance_id, train_trial_index, and per-metric count, sum, mean, variance (for example exact_match, logprob, num_completion_tokens). scenario_state.json: full prompt, temperature, max_tokens, completions, timestamps.
- Checked: head_qa, DeepSeek R1, v2.0.0: 1,000 instances, temperature 0.0 on every request, zero training examples. The v2.0.0 accuracy table (groups/json/medhelm_scenarios_accuracy.json) matches Table 1 after rounding.
- Observed: gated and private scenarios in the bucket carry `[redacted]` in place of inputs and references. I checked eight v2.0.0 DeepSeek R1 runs (shc_bmt, clear, chw_care_plan, ehrshot, dischargeme, mimic_bhc, medalign, n2c2_ct_matching). Their input and prediction fields each hold one constant value. Public runs keep full text. I did not check per_instance_stats.json for the redacted runs.
- Not the same project: the PyPI package "medhelm" (v0.8.0) and medhelm.org belong to Pacific AI (github.com/PacificAI/medhelm). medhelm.org shows a "v5.0.0" leaderboard with 31 datasets and newer models. That release is absent from the Stanford bucket.

## Limitations

Stated by the authors (Discussion): the jury was validated on two benchmarks only; 15 of 22 subcategories have one benchmark; rubrics are per benchmark, not per instance; some reformulated gold answers are flawed (MIMIC-RRS).

Observed: the jury includes three evaluated models, and self-preference is not tested. Its CI (0.100 to 0.690) overlaps the clinician CI and the BERTScore CI, from 56 items on two datasets. On ACI-Bench the jury (0.305) is below ROUGE-L (0.445), which the abstract does not mention. The paper says the experiments ran on a PHI-compliant cluster but does not describe what data reaches third-party APIs. Raw run folders show `stanfordhealthcare/...` deployments, which suggests institutional endpoints (observed).

## Relevance to our project

Reusable:
- The taxonomy. Our disclosure decision maps onto the Patient Communication and Administration tasks.
- Public tasks for local runs and baselines: MedCalc-Bench, ACI-Bench, MEDIQA-QA, MedDialog, Medec, RaceBias, MTSamples, among others.
- Private privacy tasks, as definitions only: MedConfInfo (PHI to hide from parents), PrivacyDetection (message leaks patient information), ProxySender (sender is a proxy). We can rebuild them on our own data with the same metrics.
- Metrics: macro win rate, the cost formula (tokens times list price), and MDE to test whether a routing gain exceeds noise.

What the paper warns against:
- A judge that shares a model family with a candidate inflates scores. Use a judge outside the candidate set.
- Agreement with clinicians on two datasets does not validate a jury for disclosure decisions. We need clinician labels for our own tasks.
- Maximum-token cost estimates overstate cost. Log actual tokens per request.
- Public raw outputs exist only where the data is public. The bucket redacts gated and private inputs, so those instances cannot be reused.
