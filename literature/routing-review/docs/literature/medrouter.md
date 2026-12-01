# MedRouter: Demystifying Knowledge Differences Across Medical LLMs for Routing-Based Reasoning

- Citation: Lang Cao, Binghang Lu, Yuhao Shen, Yue Guo. Preprint, no venue. arXiv:2609.33119v1 [cs.CL], submitted 27 Sep 2026. URLs: https://arxiv.org/abs/2609.33119 and https://arxiv.org/html/2609.33119v1
- Full text read: yes. I read the arXiv HTML end to end (Sections 1 to 5, Appendices A to G, reference list). I converted the HTML to text locally so table cells stayed intact. I did not check each reference entry.

## Problem and main claim

Medical LLMs know different things. A model that is weaker on average can answer questions the strongest model misses, and choosing one model per dataset leaves that coverage unused. MedRouter has an embedding-based router choose one or more specialist LLMs per question. A frozen generator then writes the final answer from the question and the specialists' reasoning. The router is trained in two stages (SCALE). Claim: MedRouter has the highest average accuracy of the compared methods with both generators (45.9 and 46.1 on eight benchmarks), above the best specialist per dataset ("Best-in-Pool", 43.6).

## Setup

- Specialists (Section 4.1): text-only BioMistral-7B, MediPhi-3.8B, OpenBioLLM-8B; vision-language MedGemma-4B, HuatuoGPT-Vision-7B, MediX-R1-8B.
- Generators (frozen): Qwen3.5-2B and Gemma-4-E2B.
- Router: frozen Qwen3-VL-Embedding-2B encoder (2,048-dim), then a trainable head with one logit per specialist.
- Benchmarks: text MedQA, MedMCQA, MedCaseReasoning, MedXpertQA-Text; multimodal SLAKE, PathVQA, VQA-RAD, MedXpertQA-MM. MedXpertQA has no training split and is used only out of distribution.
- Training: 30,000 text and 26,365 multimodal questions. Dev set 1,200. Test: 8,803 text and 10,231 image questions, 19,034 total.
- Judge: GPT-5.6-luna, a correct/incorrect check (prompt in Figure 4).
- Specialist answers: generated once offline at temperature 0.0, max 1,536 tokens. A selected specialist's reasoning, not its final answer, goes to the generator (Appendix D).

## Method

Routing (Eq. 1): one sigmoid per specialist. Select every specialist scoring at least 0.5, or the top one if none does.

Stage I (Eq. 2): binary cross-entropy on each specialist's correctness label. The generator is not used.

Stage II (Section 3.2.2): sample a routing action per specialist, then compare the generator's answer with and without the selected reasoning. The reward is

$$R_{\mathrm{PGR}}(q,\mathbf{a}_q) = C(\hat{A}_q^{+}, A) - \tfrac{1}{2}\, C(\hat{A}_q^{-}, A)$$

which gives +1, 0.5, -0.5, and 0 for the four correctness cases. REINFORCE with a learned value baseline updates only the router.

Baselines (Section 4.1): Direct, RAG (3 examples), SFT, and GRPO with a correctness reward. ML routers: majority-vote Ensemble, KNN (k=50), MLP, and an end-to-end fine-tuned Encoder Router. LLM routers: LLM Ensemble, Prompt LLM, and Router-R1.

## Results

Table 1 (accuracy %, Average is an unweighted mean over eight datasets; I recomputed MedRouter (Qwen) as 367/8 = 45.9).

- Best-in-Pool: 43.6.
- Shared ML block: Encoder Router 42.6, KNN 42.5, Ensemble 41.8, MLP 40.9.
- Qwen3.5-2B block: MedRouter 45.9 (+7.7%). Direct 37.1, SFT 39.4, Ensemble 38.7, Prompt LLM 38.9, Router-R1 34.9.
- Gemma-4-E2B block: MedRouter 46.1 (+8.2%). Direct 36.9, LLM Ensemble 40.3, Prompt LLM 37.7, Router-R1 35.2.
- Section 4.2 relative gains: MedQA 71.8 vs 62.5 (14.9%). MedCaseReasoning 19.6 with a 24.8% gain. The paper does not name that baseline. 19.6/1.248 = 15.7, which is the ML Ensemble row (observed).

Figure 1: best specialist per dataset 43.6; best global specialist 42.5; per-question oracle 64.3, a 20.7-point gap. The oracle counts a question correct if any applicable specialist is correct.

Table 2 (Qwen ablation): full SCALE 45.9; Stage I only 43.6 (-5.0%); Stage II RL only 44.8 (-2.4%); RL with correctness reward 44.7 (-2.6%). Full SCALE is best on seven of eight benchmarks.

Section 4.4: MedRouter answers 332 questions correctly when no specialist does, and SCALE uses 29 distinct routes.

Where it loses (Table 1, Qwen block): VQA-RAD 55.1 vs 57.9 for Best-in-Pool; SFT beats MedRouter on SLAKE (74.0 vs 72.0) and PathVQA (44.9 vs 43.4). The authors acknowledge the multimodal gap.

Cost: none reported.

Observed:
- The introduction calls the 43.6 figure "micro-averaged". Table 1 and the Figure 1(h) caption use unweighted means. The mean of the eight Best-in-Pool values is 43.6.
- Table 3 values for MediX-R1-8B average to 42.5, matching the "best global specialist". The text does not name it.
- The Qwen block labels a row "Ensemble" (38.7); the Gemma block labels "LLM Ensemble" (40.3). The paper does not say whether these are the same method.
- Each configuration is one training run with no seeds or intervals. The 1.2-point gap between PGR and the correctness reward is from one run.
- MedRouter beats Best-in-Pool by 2.3 points (Qwen) and 2.5 points (Gemma), on one run.

## Data and code availability

No code or data release statement. The arXiv abstract page shows no code link (observed). Benchmarks and specialists are cited as public sources (not checked). The paper does not say whether router checkpoints, specialist answer caches, or per-question routing decisions are released. Prompts (Figure 4) and hyperparameters (Appendix D) are given.

## Limitations

Stated by the authors (Appendices B and C, Section 4.2): results depend on specialist availability and reliability; evaluation covers only medical QA; the pool has three vision-capable specialists; the frozen generator cannot improve vision; the work is a research framework, not a clinical tool, and clinical use needs validation and privacy protection.

Observed:
- The method calls up to six specialists plus a generator per question. No cost, latency, or call-count analysis.
- The GPT-5.6-luna judge is not validated against human labels.
- The generator's decoding settings are not stated.
- The benchmarks are exam-style or image QA, not clinical notes or disclosure tasks.
- The oracle is an upper bound over the same test questions, not an achievable result.

## Relevance to our project

Reusable:
- The local tier. MedGemma-4B and the 3.8B to 8B text specialists are candidates for our small local model.
- The router shape: one sigmoid per candidate model, binary cross-entropy on correctness, threshold 0.5, top-1 fallback. It is cheap and can run on the note locally, before any disclosure.
- The PGR idea, adapted. Score each disclosure level by comparing its answer correctness with the full-note answer and the no-note answer. This rewards the least disclosure that keeps the answer correct.
- Offline caching of specialist answers at temperature 0, for repeatable routing comparisons.
- Baselines: Best-in-Pool, Encoder Router, KNN, majority-vote Ensemble.

What the paper warns against:
- Sending the question and specialist reasoning to a generator is a second disclosure. If the generator is cloud-hosted, each routed specialist output leaves the site. The gateway must decide disclosure at each hop.
- No cost figures. We need our own per-request cost and latency.
- Exam QA accuracy does not measure privacy leakage. We need a separate leakage metric.
- The oracle and average gains come from exam and image QA. They may not carry over to clinical notes.
- Single runs with no intervals. Use several seeds and paired tests before claiming a routing gain.
