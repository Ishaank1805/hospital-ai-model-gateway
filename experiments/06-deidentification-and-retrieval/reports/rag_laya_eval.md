# Laya as a usefulness reranker for Qwen2.5-3B: full run

Plan: label each BM25 passage by how much it changes Qwen's probability of the correct answer, fine-tune Laya on
those labels, and check on MIRAGE whether Laya's choice of passages helps Qwen more than plain BM25.

## 1. Baseline pass (MedQA train, no passage)

All 10,178 MedQA training questions (none overlap MIRAGE). Qwen2.5-3B, single forward pass restricted to the
option letters. Accuracy 0.494. 4,497 questions (44%) had p(correct) >= 0.95 and were skipped.

## 2. Usefulness labels (`rag_medqa_labels_summary.json`)

5,681 questions x BM25 top 50 over MedText = 284,050 passages, label = p(correct | passage) - p(correct).

| | |
|---|---:|
| Questions with a passage raising p(correct) by >= 0.1 | 54.9% |
| ... by >= 0.3 | 44.4% |
| Passages with delta >= +0.1 (useful) | 14.0% |
| Passages with delta <= -0.1 (harmful) | 7.7% |
| Mean delta | +0.036 |

## 3. Laya fine-tuning (`rag_laya_data_report.json`, `rag_laya_training.json`)

Splits by question: 5,113 train / 284 validation / 284 calibration questions. Train keeps all useful and harmful
passages plus an equal-sized sample of near-zero ones (92,557 cases, 39% useful); validation and calibration keep
all 50 candidates (about 12% useful). 89 cases over Laya's 1,024 tokens dropped. Anivarth's Laya-Finetune RLCD script,
same settings (4 epochs, 2,048 tokens/batch, grad accum 8, seed 20260923), one RTX 4090, 41 min/epoch. Validation CE
0.936 → 0.605 after epoch 1, then rising (0.674, 0.679, 0.706); epoch 1 exported and calibrated (noul temperature 0.5).

## 4. MIRAGE, all 7,663 questions (`rag_mirage_eval.json`)

Same BM25 top 50 for every condition, MedRAG's prompts, greedy, unparsed counted wrong (in brackets).

| Condition | MedQA | MedMCQA | PubMedQA* | BioASQ | MMLU-Med | Avg | Passages | Prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No retrieval (CoT) | **0.507** (4) | **0.481** (46) | **0.346** (6) | **0.676** (0) | **0.677** (3) | **0.537** | 0 | 204 |
| BM25 top 5 | 0.441 (90) | 0.462 (329) | 0.276 (11) | 0.605 (3) | 0.632 (42) | 0.483 | 5 | 1,208 |
| BM25 top 32 (MedRAG) | 0.478 (25) | 0.476 (180) | 0.306 (18) | 0.644 (17) | 0.658 (49) | 0.512 | 32 | 6,366 |
| MedCPT rerank, top 5 | 0.501 (34) | 0.467 (277) | 0.282 (10) | 0.618 (3) | 0.650 (27) | 0.504 | 5 | 1,049 |
| Laya rerank, top 5 | 0.449 (99) | 0.393 (445) | 0.298 (2) | 0.539 (2) | 0.611 (61) | 0.458 | 5 | 1,244 |
| Laya select (P >= 0.5, max 5) | 0.457 (85) | 0.394 (473) | 0.266 (6) | 0.553 (1) | 0.602 (56) | 0.455 | 4.05 | 1,035 |

"None of the above" outputs (not an option; always wrong): CoT 79, BM25-5 414, BM25-32 103, MedCPT-5 315,
Laya-5 560, Laya-select 585.

## Reading

- The fine-tuned Laya reranker is the worst condition: 0.458 average against 0.483 for BM25's own top 5 and 0.504
  for MedCPT. It is worst on MedMCQA (0.393 vs 0.462) and BioASQ (0.539 vs 0.605), and gains nothing on MedQA, the
  task it was trained on (0.449 vs 0.441).
- Laya reorders BM25 heavily: for 62% of questions none of its top 5 is in BM25's top 5. Its choices also make Qwen
  refuse more often than any other condition.
- Laya-select keeps passages for 92% of questions (27% of all passages score >= 0.5), so the threshold did not act
  as a "send nothing" filter.
- No retrieval condition beats Qwen without retrieval on any task, with these corpora and MedRAG's prompt. MedCPT
  comes closest on MedQA (0.501 vs 0.507).

## Untested explanations

1. Label/use mismatch: labels measure one passage's effect on a single forced-choice token with a short prompt;
   MIRAGE uses five passages together, MedRAG's prompt and free-form reasoning, where off-topic passages trigger
   refusals. A passage that moves the letter probability may not help, or may hurt, in that setting.
2. Noisy labels: when Qwen is unsure, any added text may move p(correct) by 0.1; mean delta is positive (+0.036)
   across all passages. Laya may have learned surface features of such passages rather than relevance.
3. Domain: Laya saw only MedQA vignettes; MedMCQA questions are short and fell furthest.
4. Laya never sees whether it ranks better than BM25 on held-out labels: validation CE was measured on the
   realistic 12%-positive split while training was 39% positive, so CE alone does not show it learned the labels.

## Diagnosis (`rag_diagnose.json`, `scripts/rag_diagnose.py`)

**Laya did not learn the labels.** On the 284 held-out validation questions (14,200 passages, 11.6% useful), AUC for
predicting "useful" was 0.511 for Laya, 0.539 for MedCPT and 0.514 for BM25's own order; every ranker's top 5 is
12-13% useful, the same as the base rate.

**The labels are mostly noise.** For 300 labelled questions, passages drawn from *other* questions' candidates
(unrelated to the question) raised p(correct) by >= 0.1 13.0% of the time, against 15.0% for the question's own BM25
candidates (mean delta +0.022 vs +0.036). About 87% of "useful" labels would have appeared with an unrelated passage:
for the questions Qwen is unsure of, any added text moves its answer distribution, and the passage's content adds
only about 2 percentage points on top. With labels this close to random, there was nothing for Laya to learn.
