# Does textbook RAG help a small local reader? Qwen3.5-4B on MIRAGE

Follow-up to `rag_laya_eval.md`. There, retrieval hurt Qwen2.5-3B and a fine-tuned Laya reranker was the worst
condition. On a 500-question sample, about 70% of the answers retrieval broke were refusals or format failures under
MedRAG's prompt. This run asks whether the penalty was a prompt/format artifact, whether retrieval helps a stronger
reader once that is fixed, and whether better retrieval or reranking has any headroom.

**Answer: no.** With the prompt fixed, no realistic retrieval setting helps Qwen3.5-4B, and even an answer-aware
reranker over BM25's top 50 gains under one point. The reader mostly follows whichever option the passages name.
Textbook RAG with a learned reranker (the Laya direction) is not worth pursuing for this reader and corpus.

## Setup

- Reader: `Qwen/Qwen3.5-4B` @ `851bf6e8`, bf16, thinking off, greedy, max 4,096 new tokens, vLLM 0.32.0, one RTX PRO 5000
  Blackwell. All 7,663 MIRAGE questions per condition.
- Retrieval: the same MedText BM25 top 50 and MedCPT scores as `rag_laya_eval.md`.
- `*_orig`: MedRAG's own prompts, free output. `*_fix`: one repaired prompt for both arms ("documents may be irrelevant;
  use them only if they help; always choose one option"), output constrained to JSON with an enum of the question's
  option letters; the with/without-documents prompts differ only in the document block.
- Primary endpoint: equal-weight mean accuracy over MedQA, MedMCQA and MMLU-Med (6,545 questions), the tasks the
  textbook corpus can serve. Truncated or unparsed answers count as wrong. Paired bootstrap within task (10,000
  samples). The decision rule was fixed before any Qwen3.5 result; it is in `scripts/rag_reader_fix_report.py`.
- Code: `scripts/rag_reader_fix.py` (conditions), `scripts/rag_query_variants.py` (BM25 query variants),
  `scripts/rag_reader_fix_report.py` (scoring and decision rule), `scripts/rag_reader_fix_all.sh` (run order).

## Results (question order 0)

| Condition | MedQA | MedMCQA | PubMedQA | BioASQ | MMLU | Primary | vs `cot_fix` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| `cot_orig` no retrieval, MedRAG prompt | .838 | .671 | .544 | .824 | .871 | .793 | |
| `bm25_k5_orig` BM25 top 5, MedRAG prompt | .804 | .658 | .358 | .647 | .864 | .775 | |
| `cot_fix` no retrieval, repaired | .817 | .664 | .510 | .806 | .861 | .781 | reference |
| `bm25_k5_fix` BM25 top 5 | .808 | .663 | .474 | .770 | .860 | .777 | −0.39 (−1.50, +0.72) |
| `shuf_k5_fix` 5 passages from another question | .811 | .651 | .486 | .765 | .867 | .776 | −0.43 (−1.49, +0.61) |
| `qopts_k5_fix` BM25 query = question + options | .806 | .676 | .462 | .782 | .874 | .785 | +0.47 (−0.59, +1.56) |
| `medcpt_k5_fix` MedCPT rerank of BM25 top 50 | .819 | .668 | .444 | .780 | .857 | .781 | +0.07 (−1.02, +1.17) |
| `top50gold_k5_fix` top 50 reranked toward the gold option* | .818 | .679 | .450 | .785 | .861 | .786 | +0.54 (−0.51, +1.58) |
| `oracle_k5_fix` BM25 query = question stem + gold option* | .879 | .701 | .466 | .778 | .886 | .822 | +4.14 (+3.06, +5.22) |
| `antioracle_k5_fix` same with a fixed wrong option* | .746 | .639 | .468 | .773 | .860 | .748 | −3.23 (−4.39, −2.03) |

\* Uses the answer: diagnostic upper bounds and controls, not methods. Differences in points of primary accuracy.

Truncation was 1.1–1.6% and unparsed answers 1.1–1.5% in every condition.

## Reading

1. **The old penalty was partly the prompt.** With MedRAG's prompt, BM25 top 5 costs 1.8 points (−2.9 to −0.7) on the
   primary tasks and 19/18 points on PubMedQA/BioASQ. With the repaired prompt the primary cost shrinks to 0.4 points,
   and refusal wording drops (35% → 27% of outputs), but retrieval still does not help.
2. **Passage content does not matter.** Real BM25 passages and passages from a random other question of the same task
   score the same (difference +0.04, CI −1.05 to +1.11; +0.98, −0.11 to +2.06 in the second order). A read of 40 random answer flips (Claude Haiku, checked
   against a held-back key) found the key fact in the documents in 3 of 40; 25 flips had nothing to do with the
   documents. Retrieval fixed 638 primary answers and broke 654.
3. **Better retrieval or reranking does not help either.** Adding the options to the query, MedCPT reranking and even a
   reranker that knows the answer (over the existing top 50) all stay within about ±1.6 points. BM25's top 50 rarely
   contains the answer: after answer-aware reranking, the gold option's text is in the top 5 for only 15% of MedQA
   questions (26% MedMCQA, 18% MMLU).
4. **The oracle gain is steering, not evidence.** Retrieving with the gold option gains 4.1 points, but retrieving with
   a wrong option loses 3.2. Splitting the two: about +0.45 points of shared benefit and +3.7 points of direction. On
   MedQA, wrong-option passages raise how often Qwen picks that exact option from 6.0% to 14.0%. The reader follows
   the option the documents name; it does not weigh them as evidence. For a hospital gateway this is also a safety
   issue: retrieved text that names a wrong answer moves the model toward it.
5. **The repaired, constrained prompt costs about 1.2 points without retrieval** (`cot_orig` .793 vs `cot_fix` .781),
   probably from JSON-constrained decoding. The matched comparison (`cot_fix` vs `*_fix`) is unaffected.

## What this rules out, and what it does not

- Ruled out for this reader and corpus: textbook RAG as a way to raise accuracy, and a learned passage reranker over
  BM25 candidates. A reranker cannot beat the answer-aware reranker, which gains under one point.
- Not tested: other corpora (PubMed abstracts for PubMedQA/BioASQ), dense first-stage retrieval with much better
  recall, readers trained to use evidence, and clinical-note tasks. The gateway's note-minimization work (Laya selecting
  note sentences, with human gold spans) is a different problem and is not affected by this result.

## Pre-registered decision (both question orders)

The primary conditions were rerun in a second shuffled question order (`*_s1`). Primary macro, 95% CI:

| Contrast | Order 0 | Order 1 |
|---|---|---|
| D0 original penalty (`bm25_k5_orig` − `cot_orig`) | −1.80 (−2.92, −0.69) | −2.36 (−3.46, −1.29) |
| D1 repaired retrieval (`bm25_k5_fix` − `cot_fix`) | −0.39 (−1.51, +0.73) | −0.26 (−1.30, +0.79) |
| C real vs shuffled passages | +0.04 (−1.05, +1.11) | +0.98 (−0.11, +2.06) |
| R = D1 − 0.5·D0 | +0.51 (−0.56, +1.58) | +0.92 (−0.14, +1.99) |

**Verdict: CLEAR NEGATIVE, no benefit.** The upper bound of D1 is below +1 point in both orders. The "artifact
rescue" criterion (lower bound of R above 0) is not met in either order, so the claim in Reading 1 that the repair
removes the penalty rests on point estimates, not on the pre-registered test.

Run-to-run noise: rerunning the identical no-retrieval condition in another question order changes 10.8% of choices
and flips correctness on 508 of 6,545 primary questions, while the average moves 0.14 points. Greedy vLLM decoding
depends on batch composition. Per-question labels taken from single runs (as in the first Laya experiment) carry this
noise.

## Run notes

- 2026-10-25, one GPU of the shared Blackwell host, about 6 hours of generation. Raw outputs (284 MB) are kept off the
  repository, in `~/w-stage/results/` on the laptop, with the 40 flip cases and their labels.
- The token cap was raised from 2,048 to 4,096 after a 100-question smoke test showed 2–7% truncation, before any full
  result.
- Not run: BM25 top 32 (stopped; an answer-aware top-5 rerank of the top 50 already gained under a point) and the
  wrong-target top-50 rerank (moot once the gold-target screen was null). Design review and interpretation review by a
  Codex `gpt-6.1-sol` subagent; the flip read by a Claude Haiku 5.5 subagent.
