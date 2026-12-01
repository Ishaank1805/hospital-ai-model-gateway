# PRISM: Privacy-Aware Routing for Adaptive Cloud-Edge LLM Inference via Semantic Sketch Collaboration

- Citation: Junfei Zhan, Haoxun Shen, Zheng Lin, Tengjiao He. arXiv:2511.22788v1 [cs.CR], 27 Nov 2025. Venue not stated in the fetched version (arXiv preprint). URLs: https://arxiv.org/abs/2511.22788, https://arxiv.org/html/2511.22788. Code: https://github.com/Junfei-Z/PRISM.
- Full text read: yes. Raw arXiv HTML was downloaded, converted to text, and read end to end, including tables and references. The appendix (`Appendix_PRISM.pdf`) is referenced but is not in the HTML, so it was not read.

## Problem and main claim

Cloud LLM inference sends full prompts to a third party. Existing cloud-edge schemes either route binary (edge SLM for sensitive prompts, cloud otherwise) or apply uniform local differential privacy (LDP) to every token. The authors argue that uniform noise degrades utility on benign tokens and makes the cloud answer vague ("I cannot provide information about [MASKED_ENTITY]").

The main claim is a per-prompt router with three modes (cloud-only, edge-only, collaborative), where the collaborative mode applies entity-level two-layer LDP and a cloud-written "sketch" that the edge model completes. The abstract says energy and latency fall "to 40-50% of baseline methods such as Uniform and Selective LDP." Table 1 gives about 37% to 40% (see Results).

## Setup

- Edge: a laptop with an NVIDIA RTX 3070 laptop GPU, Windows 10, `llama_cpp_python`, quantized SLMs, `gpu_layers=32`.
- Cloud: hosted LLMs over API. L1 is GPT-4o and L2 is Qwen3-235B (Table 2 caption).
- Edge SLMs: S1 Phi-3.5-mini, S2 Qwen1.5-1.8B, S3 StableLM-2-Zephyr-1.6B, S4 TinyLLaMA-1.1B (Table 2 caption).
- Data: a semi-synthetic set, four domains, 40 prompts each, so 160 prompts in total. Tourism, medical (partly adapted from PrivacyRestore), banking, and general knowledge (from MT-Bench as the non-sensitive domain).
- Baselines: Uniform LDP (Laplace noise on all tokens), Selective LDP (noise on NER-identified entities), Cloud-only, Edge-only.

## Method

Sensitivity profiling uses Presidio Analyzer for NER, with a weight in [0,1] per entity category. The risk score is $R(P)=\sum_i w_{c_i}\,\mathbb{I}(e_i)$ (Eq. 1). A context flag $\Delta$ is set when any first-person pronoun or PERSON entity appears (Eq. 2). When $\Delta>0$, every entity in the prompt is flagged (Eq. 3). So the protection is prompt-wide whenever the cue fires, not entity-level as the abstract suggests (observed).

The soft gate is a linear layer with softmax over the three modes (Eq. 4), trained with an entropy-regularized loss (Eq. 5). The paper does not say what data trains the gate, and it reports no gate accuracy. Inference takes the argmax (Algorithm 1).

Two-layer LDP splits each entity's budget as $\varepsilon_1=\varepsilon_{total}\cdot w/(w+(1-w)\alpha)$ and $\varepsilon_2=\varepsilon_{total}-\varepsilon_1$ (Eq. 6), with randomized response on the category and the value. Theorem 1 gives $(\varepsilon_1+\varepsilon_2)$-LDP per entity, and Theorem 2 gives monotonicity in $w$. The proof covers one entity. Composition across the several flagged entities of one prompt is not analysed (observed).

On the collaborative path, the perturbed prompt $P^*$ goes to the cloud as plain text. The cloud LLM writes a sketch $S$ from few-shot demonstrations (Eq. 8). The edge SLM writes the final answer from $S$ and the original $P$, which never leaves the device (Eq. 9).

## Results

Table 1 (Results section):

| Method | Completion time (s) | Energy (J) | IQ (GPT-4o judge, 1-10) |
|---|---|---|---|
| PRISM | 7.92 | 687.16 | 6.88 |
| Uniform LDP | 20.56 | 1707.6 | 5.72 |
| Selective LDP | 21.22 | 1770.8 | 5.94 |
| Edge-only | 17.84 | 1573.9 | 5.09 |
| Cloud-only | 5.13 | 296.27 | 8.14 |

The text says PRISM needs "1.54x the latency and 2.32x the energy of Cloud-only" (Results and Conclusion).

The text after Table 1 cites Figure 4 values that are not in the caption: "652 J vs. 1800+ J," "8.8 s vs. 21+ s," and IQ "up to 7.2 vs. 6.2 or lower." These do not match Table 1 (687.16 J, 7.92 s), so they probably come from different runs (observed).

Table 2 (PRISM across model pairs), completion time / energy / IQ: L1+S1 8.29 / 683.83 / 7.00; L1+S2 7.08 / 632.24 / 6.91; L1+S3 7.34 / 657.88 / 7.16; L1+S4 7.35 / 653.62 / 5.28; L2+S1 8.59 / 738.88 / 7.22; L2+S2 8.60 / 739.59 / 7.06; L2+S3 8.00 / 693.13 / 7.19; L2+S4 8.11 / 698.10 / 7.19. The text says "all pairings deliver high inference quality (IQ >= 6.9)", but L1+S4 is 5.28 (observed).

Ratio check (observed): 7.92/20.56 = 38.5% and 7.92/21.22 = 37.3% for latency; 687.16/1707.6 = 40.2% and 687.16/1770.8 = 38.8% for energy. The abstract says 40-50%.

Not reported: privacy budget values, number of runs, variance, confidence intervals.

## Data and code availability

Code: https://github.com/Junfei-Z/PRISM (first page). The synthetic dataset is described, with no release statement. The appendix the body cites is not in the HTML.

## Limitations

Stated: the paper has no limitations section. The conclusion names multi-edge collaboration as future work.

Observed:
- No privacy measurement. There is no leakage metric, no adversary model, and no re-identification test. The privacy claim is a formal per-entity epsilon bound.
- The authors' own "black dog" example shows linkage through non-entity content, and $P^*$ sends all non-entity tokens unperturbed. The method does not address that case.
- Baseline mismatch. Uniform LDP uses Laplace noise, while PRISM uses randomized response with its own budget split, so the comparison is not like-for-like.
- Judge is GPT-4o on a 1-10 scale. One run per cell, 40 prompts per domain, one edge machine.

## Relevance to our project

Reusable:
- The three modes (cloud, local, collaborative sketch) match our choice of model and disclosure level. The sketch is a middle disclosure level between "full" and "redacted": the cloud sees an abstract request and the local model fills in patient-specific detail from the full note.
- A cheap first-pass detector (NER plus a conservative context rule) can run on the edge.

Warnings:
- Do not treat the soft gate's top-1 decision as the privacy control. Its training data and error rate are unreported. A miss sends the note unredacted.
- The collaborative path still sends every non-entity token. In a clinical note, ages, dates, rare diagnoses, and locations act as quasi-identifiers. Our disclosure check has to measure these, not only entity hits.
- The paper has no leakage metric, so its privacy-utility frontier is not measured. If we cite it, we should say so.
