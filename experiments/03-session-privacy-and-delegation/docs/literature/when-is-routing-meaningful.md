# When is Routing Meaningful? Diversity and Robustness in Language Model Societies

- Citation: Fantine Huot, Michael Kaisers, Mirella Lapata (Google DeepMind). arXiv preprint arXiv:2607.09197v1 [cs.MA], 10 July 2026. https://arxiv.org/abs/2607.09197. No conference venue is stated.
- Access: full text read from a text extraction (/tmp/rpdf/meaningful.txt). The PDF was not opened, so figure values are missing.

## Problem and main claim

The authors argue that routing is meaningful only if the society is behaviourally diverse and the router is stable under surface-form variants of a query. They adapt Hierarchic Social Entropy (HSE) to LM outputs and add a robustness metric. KNN routers gain accuracy on specialist societies but lose robustness, while prompted routing stays stable.

## Setup

- The models are 112 open-source LMs (EmbedLLM) and 11 LLMs (RouterBench).
- EmbedLLM has 36,054 questions from 10 benchmarks. RouterBench has 36,497 queries from 8 datasets. Both are split 80/10/10.
- Synthetic societies (EmbedLLM only) group the 67 items into 15 subject-area experts (SA) or 5 reasoning-depth experts (RD), each scoring 1 on its own items and 0 elsewhere.
- Correctness is binary for EmbedLLM and a quality score for RouterBench. Routed accuracy is the chosen actor's score (observed; no formula is given).
- Five perturbation levels (Table 3), one per query per level, were generated zero-shot by Gemini 3.1 Flash-Lite.
- Routers are random, prompted (Gemini 3.1 Flash-Lite, 4 exemplars per actor), and KNN with k = 1, 3, 10.
- No cost model is used. Number of runs is not reported.

## Method

Each actor gets a vector of per-item scores. Actors are compared by one minus cosine similarity, with single-linkage clustering at every distance threshold. HSE integrates the Shannon entropy of cluster proportions over all thresholds, normalised by the maximum for the society size. Robustness for a query is the fraction of its perturbations routed to the same actor as the original.

## Results

Table 7 (EmbedLLM, as extracted; four values checked against the text):

| Society | HSE | Random | KNN-1 | KNN-3 | KNN-10 | Oracle |
|---|---|---|---|---|---|---|
| Full, 112 models | 0.24 | 0.43 | 0.52 | 0.57 | 0.65 | 0.97 |
| Max-HSE, n = 9 | 0.53 | 0.30 | 0.34 | 0.40 | 0.46 | 0.87 |
| HSE + accuracy, n = 9 | 0.48 | 0.33 | 0.52 | 0.59 | 0.65 | 0.92 |

- Raw HSE is 1.62 for the default pool, 3.91 for SA, 2.32 for RD and 3.19 for RD+SA (Section 6). The default curve plateaus near nine agents (Figure 3 caption).
- Best single model, always-strongest, per-task static table, cost savings at fixed quality and run-to-run noise are not reported.
- The best router in the tables is KNN-10 on the full pool, at 0.65. Prompted accuracy is only in Figure 4(a), not extractable.
- Diversity-only selection hurts routing. KNN-10 is 0.46 at n = 9 for max-HSE, versus 0.65 for the joint criterion.
- Paraphrase robustness, RouterBench prompted router (Section 7): across levels, ρ ranges from 0.589 (paraphrase) to 0.617 (syntax) on the full society, and from 0.663 (paraphrase) to 0.744 (word) on the max-HSE subset. KNN robustness appears only in Figures 5 and 6, without extractable values.
- Figure 5's parenthetical values are unlabelled. The EmbedLLM pair (0.24, 0.53) matches normalised HSE in Table 7, so they are probably HSE, not robustness (observed).

## Data and code availability

Both benchmarks are prior work the authors cite. Prompts and expert descriptions are in Appendices A.3, B.1 and C.1. No code or data release is stated (observed).

## Limitations

The authors note dependence on a fixed evaluation set, non-optimal greedy selection, sharply binary synthetic experts that may overstate separation, and single-turn scope.

Observed:
- The headline prompted-versus-KNN contrast rests on figures. No table reports prompted accuracy or robustness.
- ρ rewards constant policies (ρ = 1), and Table 7 has no constant-policy row.
- Perturbations are LLM-generated, with no human or meaning-preservation check. Level 5 adds "unrelated noise", which is not strictly meaning-preserving.
- It is unclear whether greedy selection and accuracy use disjoint splits. If not, subset accuracy is optimistic.
- Counts do not reconcile. RouterBench lists 405,467 samples (A.2), but 11 models times 36,497 queries (Section 6) is 401,467. My count of Table 6 gives 58 MMLU subjects, not 57. Extraction may cause some of this.
- Two benchmarks, single-turn queries, no cost or latency, no clinical setting.

## Relevance to our project

Reusable:
- Robustness protocol. Compute ρ per actor and per level over request text. Add clinical perturbations the taxonomy lacks, such as negation, laterality, dose edits and abbreviations.
- Noise floor. Our re-run result (about 10% of answers change) is the baseline. Report ρ for identical re-runs beside ρ for perturbations. For the RouterBench prompted router on the full society, one minus ρ is 0.38 to 0.41, and part of that could be nondeterminism.
- Baselines. Add always-local, always-cloud-full and a per-task static table, which the paper lacks.
- Pool design. HSE on a shared evaluation set can show two cloud models answer identically, so one can be dropped. Segmentation tools need a per-item score in [0, 1] on the same items.

Warnings for our setting:
- The metric assumes meaning-preserving edits leave the best actor unchanged. Disclosure options (full, redacted, minimized) change content, so hold the disclosed text fixed when measuring ρ.
- The paper's perturbation generator is a hosted LLM. Applied to real notes, it would send PHI to a cloud model, so generate locally or use synthetic notes.
- KNN routing collapsed under perturbation on specialist pools while clean accuracy rose. Clinical text varies in surface form, so an embedding gate needs ρ testing before its clean accuracy is trusted.
- ρ is one-sided. A gateway that always discloses full text, or always stays local, scores ρ = 1. Pair ρ with a leak metric and a quality metric.
