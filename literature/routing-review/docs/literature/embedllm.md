# EmbedLLM: Learning Compact Representations of Large Language Models

- Citation: Richard Zhuang, Tianhao Wu, Zhaojin Wen, Andrew Li, Jiantao Jiao, Kannan Ramchandran (UC Berkeley). arXiv:2410.02223v2 (16 Oct 2024), cs.CL. The GitHub README lists "ICLR 2025 (Spotlight)"; I did not check OpenReview. URLs: https://arxiv.org/abs/2410.02223, https://arxiv.org/html/2410.02223v2, https://github.com/richardzhuang0412/EmbedLLM, https://huggingface.co/datasets/RZ412/EmbedLLM.
- Full text read: yes (arXiv HTML, all sections and appendix). The routing figure (Fig. 4) was viewed as an image; its values are not printed, so the numbers below are visual estimates.

## Problem and main claim

Benchmarking and routing re-learn each model's behaviour for every new task. EmbedLLM learns one fixed vector per LLM from a model-by-question correctness matrix, so downstream tasks can reuse the vector with a linear layer. Claims (abstract, Sec. 5, Sec. 6): the embeddings "outperform prior methods in model routing both in accuracy and latency"; they forecast accuracy on unseen benchmarks; and they encode traits such as coding or biomedical specialisation.

## Setup

Models. 112 open-weight models (App. A.1, Table 2; model_order.csv has 112 rows). They include general chat models (Llama-2-70b-chat, Yi-34B-Chat, Mixtral-8x7B-Instruct), code models (CodeLlama-34B-Instruct, deepseek-coder) and math and physics models. Seven are medical-named: BioMistral-7B, BioMistral-7B-DARE, BioMedGPT-LM-7B, AdaptLLM/medicine-chat, AdaptLLM/medicine-LLM, AdaptLLM/medicine-LLM-13B, Writer/palmyra-med-20b.

Tasks. 36,054 questions from the test sets of 10 benchmarks: MMLU, TruthfulQA, SocialQA, PIQA, MedMCQA, MathQA, LogiQA, GSM8K, GPQA, ASDiv (Sec. 4.2). The paper gives no per-benchmark counts. Sec. 5.3 implies about 14,000 MMLU questions. Modality: text. Only correctness is stored.

Scoring. Binary correctness from lm-evaluation-harness (Sec. 4.2). Questions are embedded with all-mpnet-base-v2 (768-d). Correctness matrix: 112 × 36,054. Split: random 80/10/10 by question.

Cost model. None. The paper reports routing speed and memory, not dollars.

## Method

Encoder: a learned vector per model, and a projection of each question embedding into the same space. Decoder: the Hadamard product of the two, then a linear classifier, trained with BCE loss (Eq. 1). The authors call this matrix factorisation (MF). Routing (Sec. 5.2) picks the model with the highest predicted correctness. Benchmark-accuracy prediction (Sec. 5.3) fits a linear regression from model embeddings, trained with leave-one-benchmark-out data.

## Results

Table 1 (Sec. 5.1), correctness forecasting on unseen questions, by training-set size:

| Training questions | KNN | Matrix Factorization |
|---|---|---|
| 1K | 0.6372 | 0.6443 |
| 5K | 0.7078 | 0.7331 |
| 10K | 0.7107 | 0.7362 |
| 15K | 0.7128 | 0.7378 |
| 20K | 0.7143 | 0.7390 |
| 25K | 0.7146 | 0.7394 |
| Full (29K) | 0.7152 | 0.7409 |

Routing (Sec. 5.2, Fig. 4). Metric: fraction of test questions where the chosen model is correct. Baselines: single-best model and a "weighted" random router. Visual estimates from the bars: overall MF about 0.67, single-best about 0.60, weighted about 0.53. Per benchmark, MF is at or below single-best (for example MMLU about 0.85 vs 0.86, PIQA about 0.87 vs 0.89). No oracle is reported. The overall bar compares one global best model with per-benchmark routing, which the paper itself says is not like-for-like.

Speed (Sec. 5.2). 3.80 s to route 3,000 questions on one A100, averaged over 50 trials; under 1 GB GPU memory for training. The paper compares this with the causal-LLM router of Ong et al. (2024): "15x faster" and "60x cheaper" in memory than fine-tuning Llama-3-8B as a router.

Benchmark accuracy prediction (Sec. 5.3, Fig. 5). Significant Kendall-tau results out of 100 random model splits: MathQA 100, LogiQA 100, MedMCQA 100, PIQA 98, TruthfulQA 96, MMLU 94, GSM8K 93, GPQA 10, ASDiv 6, SocialQA 3. Predicting MMLU from the other questions "saves an inference cost of 14,000 questions" (Sec. 5.3).

Probing (Sec. 6). Adding MMLU to training helps other benchmarks most; adding others hurts GPQA. Math benchmarks help each other.

## Data and code availability

- Code: github.com/richardzhuang0412/EmbedLLM. GitHub reports no licence (licence field null). The README clone URL is a placeholder (observed).
- Data: huggingface.co/datasets/RZ412/EmbedLLM, Apache-2.0. Files: model_order.csv (112 models), question_order.csv (19.8 MB), train/val/test.csv (2.70 GB, 273 MB, 282 MB; columns prompt_id, model_id, category_id, label, prompt, model_name, category), train/val/test_x.pth (20.4 GB, 2.06 GB, 2.06 GB), train/val/test_y.pth, question_embeddings.pth (110 MB), optimal_mf_model_embeddings.pth (105 KB), and a scalability folder. The top-level files total about 28 GB (observed). I downloaded only the small files.
- Medical content: MedMCQA is one of the 10 benchmarks. The paper gives no count for it, and I did not count the CSVs. The 7 medical models above are in the matrix.

## Limitations

Stated (Sec. 7): the dataset is small (112 models) and sparse; the embeddings depend on a fixed model pool, so new models need retraining; only correctness is modelled, not outputs.

Observed:
- Routing is tested on the same question distribution the embedder was trained on. There is no cross-benchmark routing test.
- Routing uses correctness alone. Cost, latency and disclosure are absent.
- The weighted random baseline depends on the router's own selection proportions (Sec. 5.2), so it is not an independent baseline.
- Fig. 4 has no oracle and no printed values.

## Relevance to our project

Reuse:
- A correctness matrix over our candidates (small local models, cloud models, specialist tools, disclosure levels) on clinical questions, with one learned vector per candidate. A new local model could then be scored without running the full benchmark, but only once it is in the matrix.
- Benchmark-accuracy prediction (Sec. 5.3) as a cheap screen for a new model. It must be validated on clinical notes before any routing decision uses it.
- The weighted random baseline (Sec. 5.2) as a floor: the router must beat random allocation under the same budget.
- Probing (Sec. 6.1) to check that local medical models cluster as expected.

Warnings:
- The 7 medical models are specialists tested on exam-style questions. That accuracy does not transfer to note-level tasks.
- Routing by correctness ignores cost and disclosure. Our utility must include privacy loss.
- Fixed-pool retraining means the pool must be frozen per release, or the embeddings retrained on each change.
