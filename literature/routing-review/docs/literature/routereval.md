# RouterEval: A Comprehensive Benchmark for Routing LLMs to Explore Model-level Scaling Up in LLMs

- Citation: Zhongzhan Huang, Guoming Ling, Yupei Lin, Yandong Chen, Shanshan Zhong, Hefeng Wu, Liang Lin (Sun Yat-sen University). arXiv:2503.10657v2 (20 May 2025), cs.CL. Findings of EMNLP 2025, ACL Anthology 2025.findings-emnlp.208; the page range 3860–3887 comes from a search summary. URLs: https://arxiv.org/abs/2503.10657, https://arxiv.org/html/2503.10657v2, https://aclanthology.org/2025.findings-emnlp.208/, https://github.com/MilkThink-Lab/RouterEval, https://huggingface.co/datasets/linggm/RouterEval.
- Full text read: yes (arXiv HTML v2, main text and appendices A–G). Scaling curves (Fig. 2, Fig. 7) and Figs. 4–6 are images I did not read; all numbers below come from tables.

## Problem and main claim

Existing router benchmarks have few candidate LLMs, narrow tasks or closed records. RouterEval builds 12 LLM evaluations from over 200,000,000 performance records over 8,576 LLMs (Table 4 total). Claims: (i) "model-level scaling up": with a capable router, performance rises with the number of candidates and "can even surpass the performance of the best single model in the pool" (abstract, Sec. 3); (ii) existing routers "still have significant room for improvement" (abstract, Sec. 5.3). The scaling evidence (Sec. 3) uses simulated routers r_o(p) that mix the oracle with random choice, not trained routers. Cost is excluded (Sec. 2, Sec. 6(5)).

## Setup

Models. 8,576 LLMs; 1,800 to 5,000 per benchmark (App. A, B). Most are 7B open models (App. B). Names are in the code, not the paper.

Tasks (Table 4; #Train/#Val/#Test; reference model and score): ARC 937/117/118 (GPT-3.5, 0.852); HellaSwag 8033/1004/1005 (GPT-4, 0.953); MMLU 11215/1397/1430 (GPT-4, 0.864); TruthfulQA 653/82/82 (Qwen1.5-32B, 0.669); Winogrande 1013/127/127 (GPT-4, 0.875); GSM8k 1055/132/132 (GPT-4, 0.920); IFEval 432/54/55 (GPT-4, 0.769); BBH 4607/577/577 (GPT-4, 0.830); GPQA 952/120/120 (GPT-4, 0.397); MUSR 604/76/76 (GPT-4, 0.699); MATH Lvl 5 1057/131/136 (GPT-4, 0.400); MMLU-PRO, printed "MMMU-PRO", 9625/1203/1204 (GPT-4 Turbo, 0.637).

Items are scored correct or incorrect, except TruthfulQA, which the test code treats as non-binary. Text only. Inputs are RoBERTa embeddings of the question; splits are 8:1:1 (Sec. 4.1). The label marks all correct models (Sec. 2). No cost model.

Candidate pools (Sec. 4.2). Easy: m in {3, 5}. Hard: m in {10, 100, 1000}. Three group types are drawn from models scoring 0.1 to 0.9: all-strong, all-weak, strong-to-weak. Results are averaged over the three.

## Method

A router is an m-way classifier from question embedding to model. The oracle r_o picks a correct model. r_o(p) uses the oracle with probability p, otherwise uniform random (Eq. 2). Existing routers (Sec. 5.2, App. E): LinearR, MLPR (hidden 256), C-RoBERTa (k-means, k=3), PRknn (kNN, K=5), and MLC. Metrics (Sec. 5.1): mu_o is the mean performance of chosen models; V_R = mu_o / reference score; V_B = mu_o / best single model in the candidate set; E_p is the entropy of routing choices, a bias diagnostic.

## Results

MMLU values from Tables 1 and 6 (mu_o, V_R, V_B, E_p):

| Router | m=3 | m=5 | m=10 |
|---|---|---|---|
| Oracle r_o | 0.89, 1.03, 1.35, 1.00 | 0.92, 1.07, 1.63, 1.49 | 0.97, 1.13, 1.85, 2.17 |
| r_o(0.5) | 0.75, 0.87, 1.11, 1.47 | 0.75, 0.87, 1.24, 2.14 | not extracted |
| Best existing | LinearR 0.74, MLPR 0.74 (V_R 0.85, 0.86) | MLPR 0.70 (V_R 0.81) | LinearR 0.67, MLPR 0.67 |
| Random | 0.62, 0.71, 0.88, 1.59 | 0.58, 0.67, 0.86, 2.32 | not extracted |

Oracle at larger pools (Table 6, MMLU): m=100 gives 1.00, 1.16, 1.94, 5.31; m=1000 gives 1.00, 1.16, 1.53, 8.56.

Text claims: selected LLMs "still lag significantly behind the best single models in most settings", with V_R <= 1 and V_B <= 1 for existing routers (Sec. 5.3). No router is best on every benchmark. In Table 3, C-RoBERTa has E_p = 0.00 on strong-to-weak groups at m=3 and m=5 (collapse to one model). For MMLU at m=10, the all-weak oracle "can reach 0.95" while each model in that group scores at most 0.3 (Sec. 4.2).

Cost savings at fixed quality are not reported.

## Data and code availability

- Code: github.com/MilkThink-Lab/RouterEval, MIT (GitHub API). Includes baseline routers and test_router.py, which runs each baseline script and prints its output. The README asks custom routers to print mu, vb and ep.
- Data: huggingface.co/datasets/linggm/RouterEval, MIT. router_dataset.zip (267,235,441 bytes) holds 12 pickles totalling 4,464,800,719 bytes uncompressed (mmlu_router_dataset.pkl is 1,233,043,840 bytes). Also leaderboard_score.zip (83,796,200 bytes), leaderboard_prompt.zip (51,477,641), leaderboard_embed.zip (456,872,016), and full_data/ with raw outputs for 12 benchmarks. Baidu and Google Drive mirrors are in the README.
- Schema (from test_router.py; pickles not opened): router_dataset[difficulty][m][config]['data'] holds train_score, val_score, test_score (train_label for TruthfulQA); router_dataset['prompt'] holds the prompt splits.
- Medical content: no medical benchmark. MMLU uses the 57 hendrycksTest subjects (utils.py, scenarios_old). Medical subjects in that list: anatomy, clinical_knowledge, college_medicine, medical_genetics, professional_medicine; biology, virology, nutrition and human_aging are borderline. Per-subject sizes are not in the paper, and I did not count them.

## Limitations

Stated: cost and hallucination are not optimised (Sec. 2, 6(5)). Data volume limits router quality (Limitations). The most cost-effective pool is about 3 to 10 candidates (Limitations).

Observed:
- Table 4 says "MMMU-PRO"; the text and HF folder say MMLU-PRO.
- The 200M records are not used as training data in the experiments (Sec. 5).
- Routers are trained and tested per benchmark, with no cross-benchmark test.
- V_B needs a best-single value (Perf.(BSM)) that the paper never prints.
- Tables are rounded to two decimals, so many differences are at rounding level.
- Oracle ties count any correct model as optimal (Sec. 2), so cost plays no role.

## Relevance to our project

Reuse:
- Candidate groups (Sec. 4.2: all-strong, all-weak, strong-to-weak) map onto our pool of local models, cloud models and specialist tools. The paper calls the 3 to 5 candidate regime most cost-effective.
- V_R and V_B reporting, plus E_p as a collapse check. A gateway that always picks one arm would show low E_p.
- Baselines: uniform random, r_o(0.5), PRknn, LinearR/MLPR, with the oracle as an unattainable ceiling.
- test_router.py as a harness template for our own router code.

Warnings:
- The paper ignores cost, latency and privacy. Our main decision, disclosure level, is absent.
- The oracle picks any correct model regardless of cost or privacy, so it is not a target.
- Existing routers mostly stay below the best single model (V_B <= 1). A "strongest cloud model, full disclosure" baseline may be hard to beat on accuracy, so privacy gains must be shown separately.
- The scaling evidence uses simulated routers, not trained ones.
- MMLU exam items are not clinical notes. We need our own clinical candidate-by-task matrix.
