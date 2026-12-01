# Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing

- Citation: Dujian Ding, Ankur Mallick, Chi Wang, Robert Sim, Subhabrata Mukherjee, Victor Ruhle, Laks V.S. Lakshmanan, Ahmed Hassan Awadallah. arXiv:2404.14618v1 [cs.LG], 22 Apr 2024. The brief gives ICLR 2024 as the venue, and the fetched text does not confirm it. URLs: https://arxiv.org/abs/2404.14618, https://arxiv.org/html/2404.14618. Code: https://github.com/m365-core/hybrid_llm_routing. arXiv license: CC BY-NC-ND 4.0.
- Full text read: yes. Raw arXiv HTML (v1) was read end to end, including Tables 1 to 5, Appendices A to C, and references.

## Problem and main claim

Small models on edge devices are cheap but lag on quality. Large cloud models are accurate but expensive. The router sends each query to exactly one model, small (S) or large (L), based on a predicted quality gap, and a threshold set at test time controls the trade-off.

The abstract claims "up to 40% fewer calls to the large model, with no drop in response quality." Table 1 shows that "no drop" holds only for the closest model pair.

## Setup

- Data: MixInstruct (Jiang et al., 2023), with four sources (Table 5, Appendix B). Training uses 10k queries sampled from the training split, with 10 responses per model per query. Validation and test are the MixInstruct splits, 5k each (Section 4.1).
- Rendering note: the HTML duplicates digits, so the text's "1010k" and "55k" are 10k and 5k (Appendix B's "2020k" total confirms).
- Router: DeBERTa-v3-large (300M), trained for 5 epochs with the best checkpoint picked on validation (Section 4.1). The text shows "55 epochs" because of the same rendering issue. Hardware: one NVIDIA A100 80GB.
- Quality: BART score. Cost advantage: the fraction of queries sent to the small model (Section 2.3).

## Method

The quality gap is $H(x)=q(S(x))-q(L(x))$, a random variable because LLM outputs vary (Section 3). Three routers are compared.
- $r_{det}$: hard labels from one sample per model, binary cross-entropy (Eq. 1).
- $r_{prob}$: soft labels estimated from 10 samples per model (Eq. 2).
- $r_{trans}$: shifted labels $\Pr[H(x)\ge -t^*]$, where $t^*$ is chosen by grid search to maximize the mean pairwise difference between labels (Eqs. 3 and 4). The value of $t^*$ is not given in the text.

At test time, a threshold on the router score decides which queries go to the small model.

## Results

Table 1, BART score drop (%) relative to all-at-large. Each pair has three columns, $r_{det}$, $r_{prob}$, $r_{trans}$.

| Cost advantage | Pair 1: S Llama-2 7b, L Llama-2 13b | Pair 2: S Llama-2 13b, L GPT-3.5-turbo | Pair 3: S FLAN-t5 800m, L Llama-2 13b |
|---|---|---|---|
| 10 | 0.1 / -0.1 / 0.1 | 0.1 / -0.1 / 0.2 | 2.3 / 2.2 / 2.1 |
| 20 | 0.1 / 0.0 / 0.0 | 1.0 / 0.8 / 0.8 | 5.8 / 5.8 / 4.7 |
| 40 | 0.2 / 0.1 / 0.0 | 3.5 / 3.4 / 2.9 | 13.8 / 13.1 / 10.3 |

Section 4.2 (medium gap): "All routers achieve 20% (40%) cost advantage with <=1% (<=4%) quality drop." Section 4.2 (large gap): "$r_{trans}$ achieves 40% cost advantages with 10.3% quality drop, which is 3.5% and 2.8% lower than $r_{det}$ and $r_{prob}$."

Table 4 (Appendix A.1, four further pairs, 40% cost advantage): the drops are 0.0 / -0.1 / 0.0, 4.1 / 4.1 / 3.6, 19.3 / 19.8 / 17.4, and 19.2 / 19.4 / 16.5. The column headers are garbled in the markup. I read them as four pairs of three routers.

Table 3 (thresholds chosen on 500 validation samples, drop limit 1%). Pair 1, $r_{det}$: validation 0.99% drop at 98.20% cost advantage, test 1.60% at 98.56%. Pair 2, $r_{det}$: test 0.55% at 15.15%. Pair 3, $r_{trans}$: test 1.02% at 5.05%.

Observed: the test drop for pair 1 exceeds the 1% design limit. The paper acknowledges this in Section 4.5.

Table 2 (latency per query): router 0.036 ± 0.002 s, FLAN-t5 800m 0.46 ± 0.039 s, Llama-2 7b 7.99 ± 0.15 s, Llama-2 13b 14.61 ± 0.27 s. GPT-3.5-turbo was not measured. The text says the router is "nearly 10x faster" than the fastest LLM. 0.46/0.036 is about 12.8 (observed).

Section 4.6 (GPT-4 score as a second judge, correlations $r=0.46$, $\rho=0.44$ for "high correlation"): 20% cost advantage with up to 1% drop, and 40% with up to 2.1% drop. Section 4.7 (pair transfer, $r=0.76$, $\rho=0.71$): 20% with up to 1.6% drop, and 40% with up to 4.1% drop.

Observed: $r=0.46$ labelled "high correlation" is generous.

## Data and code availability

Code: https://github.com/m365-core/hybrid_llm_routing. MixInstruct is public (Jiang et al., 2023), and the paper gives no separate link. Trained router weights are not mentioned.

## Limitations

Stated (Section 5): routing uses only the query text, so task-aware routing is future work. N-model routing and out-of-distribution generalization are also future work. Better evaluation metrics are needed. Section 4.6 and 4.7 say that routers transfer only when quality gaps correlate across metrics or model pairs.

Observed:
- The main results use BART score, both to create training labels and to measure quality. The GPT-4 check is the only independent quality signal.
- The Table 1 split (validation or test) is not stated.
- The model pairs and the MixInstruct responses are fixed, and the data is not clinical.
- The "cost advantage" is a call share, not dollars, latency, or energy.

## Relevance to our project

Reusable:
- Edge-small with cloud-large is the same topology as an on-device versus cloud gateway. The threshold as a user-set knob (Section 4.5), calibrated on a small validation sample to meet a stated drop limit, is a procedure we can reuse with a clinical drop limit.
- Checking quality-gap correlation before reusing a router on a new model pair (Section 4.7) is a cheap gate for adding models.
- A 300M-parameter encoder at 0.036 s per query fits on the edge.

Warnings:
- The router sees the query but has no notion of sensitivity. A hard query with patient details could be sent to the cloud model. Privacy has to be a constraint outside the router, not something it learns.
- The "no drop" claim in the abstract holds only for pair 1. For a 40% cost advantage on the larger gap, the drop rises to 10.3% to 13.8% (Table 1). Do not quote the abstract's claim for our setup.
- The quality metric is BART score, not clinical correctness or safety. A router trained on these labels will optimize fluency and overlap.
