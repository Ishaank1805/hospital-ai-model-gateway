# FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance

- Citation: Lingjiao Chen, Matei Zaharia, James Zou. arXiv:2305.05176v1 [cs.LG], 9 May 2023. Venue not stated in the fetched version. URLs: https://arxiv.org/abs/2305.05176, https://arxiv.org/html/2305.05176. The fetched HTML is v1 only. I did not check later versions.
- Full text read: yes. Raw arXiv HTML was read end to end, including Tables 1 to 3, Figures 3 to 5 captions, and references.

## Problem and main claim

API LLM prices differ by up to two orders of magnitude (Table 1). The paper names three cost strategies: prompt adaptation, LLM approximation (cache, fine-tuning), and LLM cascade. It proposes FrugalGPT, a cascade that queries cheap APIs first and accepts an answer when a learned scorer rates it reliable, otherwise it escalates.

The abstract claims FrugalGPT "can match the performance of the best individual LLM (e.g. GPT-4) with up to 98% cost reduction or improve the accuracy over GPT-4 by 4% with the same cost."

## Setup

- 12 APIs from five providers: OpenAI, AI21, CoHere, Textsynth, ForeFrontAI. Prices were retrieved in March 2023 (Table 1).
- Datasets (Table 2): HEADLINES (finance, 10,000 examples, 8 in-prompt examples), OVERRULING (law, 2,400, 5), COQA (passage reading, 7,982, 2).
- Cascade length 3. Each dataset is randomly split into a training part (to learn the cascade) and a test part. The split ratio is not stated.
- Baseline: the best individual LLM per dataset (GPT-4 for HEADLINES and OVERRULING, GPT-3 for COQA; Table 3). Model ensembles such as FrugalML are discussed but not compared.

## Method

A cascade is a list of APIs $L$ with a scorer $g(q,a)\in[0,1]$ and a per-stage threshold $\tau_i$. The answer from stage $i$ is returned if $g>\tau_i$, otherwise the next API is called (Section 3). The cost of API $i$ is $c_i(p)=\tilde c_{i,2}\|f_i(p)\|+\tilde c_{i,1}\|p\|+\tilde c_{i,0}$ (Section 2). The optimization chooses $L$ and $\tau$ to maximize accuracy subject to expected cost at most $b$. The paper calls this mixed-integer and uses a specialized optimizer that prunes lists by answer disagreement and interpolates the objective from samples.

The scorer is a DistilBERT tuned for regression. The HEADLINES case study has budget $6.5, one fifth of GPT-4's cost. It calls GPT-J and accepts if the score exceeds 0.96. Otherwise it calls J1-L and accepts if its score exceeds 0.37. Otherwise it calls GPT-4 (Section 4, "A Case Study").

## Results

Table 3, cost to reach the best individual LLM's accuracy:

| Dataset | Best individual LLM | Its cost | FrugalGPT cost | Savings |
|---|---|---|---|---|
| HEADLINES | GPT-4 | 33.1 | 0.6 | 98.3% |
| OVERULLING (sic) | GPT-4 | 9.7 | 2.6 | 73.3% |
| COQA | GPT-3 | 72.5 | 29.6 | 59.2% |

The text describes savings as "from 50% to 98%." The table does not state the cost unit.

Observed: (33.1 - 0.6)/33.1 = 98.2%, not 98.3%, and (9.7 - 2.6)/9.7 = 73.2%, not 73.3%. Rounding of the printed costs probably explains the gap.

Other numbers:
- HEADLINES case study: "cost is reduced by 80%, while the accuracy is even 1.5% higher" (Figure 3 caption and text).
- OVERRULING: "a 1% accuracy gain while reducing costs by 73%" versus GPT-4 (Section 4, "Performance and Cost Trade-offs").
- Accuracy gain ceiling: Figure 5 caption says "by up to 5%." The abstract and introduction say 4%.
- Maximum performance improvement (Figure 4 text): about 6% of HEADLINES cases where GPT-4 is wrong and GPT-C, GPT-J, or J1-L is right. On COQA, 13% of cases where GPT-4 errs are answered correctly by GPT-3.

Absolute accuracies appear only in Figure 5, not in the text. I could not read them from the fetched HTML.

## Data and code availability

The fetched HTML has no code or data availability statement. The datasets are public and cited in the references (HEADLINES: Sinha and Khandait 2021; OVERRULING: Zheng et al. 2021; COQA: Reddy et al. 2019). No link to the cascade code is given.

## Limitations

Stated (Section 5): the cascade needs labeled examples from the same or a similar distribution. Learning the cascade is a one-time cost. Latency, fairness, privacy, environmental impact, and uncertainty are not addressed. When all APIs in a chain agree, FrugalGPT still queries all of them, and avoiding this is an open problem.

Observed:
- A cascade sends the same query to up to three providers in sequence. The paper does not discuss the disclosure cost of this.
- Scorer accuracy is not reported. A wrong answer that clears the threshold is accepted with no warning.
- The prices are from March 2023, so the cost ratios are out of date.
- Three datasets, none clinical. The test split size and any variance are not reported.
- The metric for COQA is not specified in the text.

## Relevance to our project

Reusable:
- The scorer-then-escalate pattern is a cheap accept-or-defer gate. For us, a local model answers, a scorer checks the answer, and escalation happens only if the privacy gate allows it.
- The cost model and the budget constraint (expected cost at most $b$) map onto a gateway budget.
- The paper learns thresholds from labeled training data. We would need labeled clinical data to fit ours.

Warnings:
- Every stage is a third-party call, so a cascade multiplies disclosure. For PHI, the list should be limited to local models, and each escalation should re-check what it discloses.
- The scorer decides when to stop. Its errors are silent, so the gate needs its own calibration against clinical labels.
- "Matches GPT-4" is measured on the paper's own labeled test distribution, not on clinical notes.
