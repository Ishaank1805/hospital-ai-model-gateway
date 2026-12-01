# RouteLLM: Learning to Route LLMs with Preference Data

- Citation: Isaac Ong, Amjad Almahairi, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph E. Gonzalez, M Waleed Kadous, Ion Stoica. arXiv:2406.18665v4 [cs.LG], 23 Feb 2025. Venue not stated in the fetched text. URLs: https://arxiv.org/abs/2406.18665, https://arxiv.org/html/2406.18665.
- Full text read: yes. Raw arXiv HTML was read end to end, including Tables 1 to 7, Appendices A to F, and references.

## Problem and main claim

The paper studies binary routing between a strong model (gpt-4-1106-preview) and a weak model (Mixtral 8x7B), with one LLM call per query. A router estimates $P(\text{win}_s \mid q)$, and a threshold $\alpha$ turns that into a routing decision (Eqs. 1 and 2).

The headline claim is "reduce costs by over 2 times without sacrificing response quality" (abstract). The quality target is a performance gap recovered (PGR), so "without sacrificing" needs the PGR qualifier (see Results).

## Setup

- Training data: 80k Chatbot Arena battles, pruned to 65k pairwise comparisons across 64 models in 10 tiers, with 5k held out for validation. Only winner identities are kept (Sections 4.1 and 5).
- Augmentation: D_gold is about 1,500 MMLU validation questions, described as "less than 2% of the overall training data." D_judge is about 120K GPT-4-judged samples costing about $700 (Sections 4.1.1 and 5).
- Evaluation: MMLU (14,042 questions), MT Bench (160), GSM8K (over 1,000). Contamination was removed by embedding similarity above 0.95 (Appendix B). The number of removed items is not reported.
- Strong model gpt-4-1106-preview. Weak model Mixtral 8x7B (Section 5).

## Method

Four routers are compared (Section 4.2): similarity-weighted Bradley-Terry ranking, solved at inference time (Eqs. 9 and 10); matrix factorization (Eqs. 11 and 12); a BERT-base classifier (Eq. 13); and a causal Llama 3 8B classifier.

Metrics: call percentage $c$ (Eq. 4), PGR (Eq. 6), APGR as the area under the PGR-vs-cost curve (Eqs. 7 and 8, ten-point approximation), and CPT(x%), the minimum strong-model call share that reaches x% PGR (Section 3.2).

## Results

Table 1, MT Bench, trained on Arena plus D_judge: Random CPT(50%) 49.03%, CPT(80%) 78.08%, APGR 0.500. SW Ranking 23.21%, 36.04%, 0.759 (+51.8%). Matrix Factorization 13.40%, 31.31%, 0.802 (+60.4%). BERT 19.58%, 34.02%, 0.751 (+50.2%). Causal LLM 31.50%, 48.75%, 0.679 (+35.8%).

Table 1, Arena only: BERT 78.09%, 87.64%, 0.391 (-21.8%). SW Ranking 37.85%, 58.99%, 0.610 (+22.1%).

Table 2, MMLU 5-shot, Arena plus D_gold: Random 50.07%, 79.93%, 0.500. SW Ranking 35.40%, 71.55%, 0.603 (+20.7%). Matrix Factorization 35.46%, 71.40%, 0.597 (+19.5%). Arena-only routers are at or below random on MMLU (for example SW Ranking CPT(50%) 55.82%, APGR 0.473).

Table 3, GSM8K 8-shot, Arena plus D_judge: Random 50.00%, 80.08%, 0.497. Causal LLM 33.64%, 63.26%, 0.622 (+25.3%).

Table 4, MT Bench with the same routers and no retraining: Claude 3 Opus/Sonnet, SW Ranking 23.27%, 51.85%, 0.772 (+56.6%). Llama 3.1 70B/8B, SW Ranking 21.18%, 29.39%, 0.767 (+49.8%).

Table 6, cost ratio versus GPT-4: MT Bench 3.66 at CPT(50%) and 2.49 at CPT(80%). MMLU 1.41 and 1.14. GSM8K 1.49 and 1.27. Section 5.4 defines these as the inverse ratio of GPT-4 calls against random, so they measure call share, not dollars.

Table 1 caption: the MT Bench score at CPT(50%) is 8.8, which is "95% that of GPT-4's score (9.3)." Table 2 and 3 captions give the same kind of statement for MMLU (92% of 81) and GSM8K (87% of 86).

Table 7 (routing overhead): SW Ranking $39.26 per million requests at 2.9 requests/s; Matrix Factorization $3.32 at 155.16 requests/s; BERT $3.19 at 69.62; Causal LLM $5.23 at 42.46. The paper says SW Ranking adds "no more than 0.4%" to GPT-4 generation cost (Section 5.5).

Observed: the "over 2x" claim is about recovering 50% of the gap. On MT Bench that is 95% of GPT-4's score. On MMLU and GSM8K it is 92% and 87%. So "without sacrificing quality" means a real drop, which the paper reports only in captions. The 80% PGR cost ratios are lower (2.49, 1.14, 1.27).

Observed: the text's "approximately 20%" (Table 2) and "17%" (Table 3) call savings do not match the tables, which give 17% to 29% and 33% (CPT(50%)) or 21% (CPT(80%)).

## Data and code availability

Section 1: "We open source our framework for training, serving, and evaluating LLM routers." No URL is given in the text. The release status of D_judge is not stated.

## Limitations

Stated (Section 6): real query distributions may differ from benchmarks. Only two-model routing is studied. Router performance varies widely between routers trained on the same data without a clear explanation.

Observed:
- The judge (GPT-4) is used both to label D_judge and to score MT Bench, so the MT Bench result may favor the judge's preferences.
- Only the random router is given a confidence interval in the tables.
- Arena-only routers are at or below random on MMLU and GSM8K, so the method depends on in-domain labels.
- The only baseline is random. No cascade or quality-classifier baseline is compared, and FrugalGPT (Chen et al., 2023) is not in the experiments.

## Relevance to our project

Reusable:
- The router sees only the query text and makes one call, which matches our per-request model choice. The user-set threshold $\alpha$ and the CPT metric are simple to adopt for reporting.
- Table 4 shows the routers transfer to new model pairs without retraining. That is useful when we add or swap a model.
- The overhead measurement in Table 7 is a template for our gateway's latency budget.

Warnings:
- The router has no notion of privacy. A query sent to the strong model goes to a cloud API in full. Our disclosure decision cannot come from a quality or cost signal. For PHI, the router must not be allowed to choose the cloud, whatever it predicts.
- The labels come from a judge, not from clinical correctness. For clinical routing we would need in-domain labels, as D_gold provides for MMLU.
- Do not quote "over 2x without sacrificing quality" without the PGR definition.
