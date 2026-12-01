# Project map: what has been done, what holds, what doesn't

Audit of every branch as of 2026-10-28. Each number below was read from a results file on the named branch. The
serious claims were re-checked by hand. "Our CI" marks paired confidence intervals recomputed during this audit,
not by the original author.

## The project in one paragraph

The original hypothesis (Ishaan, `origin/ishaan:README.md` §2) was that a gateway that *jointly* picks a model and
minimizes what it discloses beats plain routing or plain de-identification on privacy, utility and cost. An early
version of the README (commit `b3b479d`) planned five systems (A–E) and an n2c2 2018 external evaluation, and said
"System E must empirically outperform Systems C and D". That plan was removed in `e78de0b` and **never run**. What
the project actually did is four separate component studies:
1. Redaction
2. Evidence selection (minimization)
3. Downstream QA on the minimized notes
4. Retrieval/RAG

None of them tests the joint routing hypothesis. All clinical data is synthetic (Asclepius notes), and no labels
anywhere were checked by a human.

## Branches

`main` is empty (`6a71097`). Everything lives on side branches:

| Branch | Author | Dates | What it adds |
|---|---|---|---|
| `ishaan` (includes `improve-selector-inference`) | Ishaan | Oct 11–12 | Gateway, joint routing policy, redactor, privacy auditor, PubMedBERT evidence selector, Gemini/hybrid labels, leakage and QA benchmarks, slides |
| `anivarth` | Anivarth | Oct 11–12 | Benchmark spec; Presidio and pyDeid redaction adapters; base Laya selection pilot; CPU thermal guard |
| `anivarth-laya-minimization` | Anivarth | Oct 15–16 | Laya fine-tuned as an evidence selector; downstream QA |
| `anivarth-laya-privacy-redaction` | Anivarth | Oct 15–16 | Laya fine-tuned as a PHI redactor |
| `anivarth-expeirment-benchmarking-retreival` | Anivarth | Oct 19 | Pretrained Laya reranking MedCPT on a BioASQ-derived set; weekly slides |
| `vikesh/exp/laya-rag-utility` | Vikesh | Oct 19 | MedRAG reproduction; Laya trained on Qwen "usefulness" labels |
| `vikesh/exp/rag-reader-fix` (local, uncommitted) | Vikesh | Oct 25 | Does textbook RAG help Qwen3.5-4B once the prompt is fixed? |

## Data

| Data | Size | Origin | Labels | Label quality |
|---|---|---|---|---|
| `data/selector_{train,val,test}.jsonl` | 3,000 / 300 / 300 patients | Asclepius synthetic notes, tasks QA / RE / TIE | Evidence spans by lexical alignment to the answer | Weak. Gold-span audit: 49.5% fully supported, 50.5% partial (`gold_span_audit_summary.json`) |
| `data/selector_{train,val}_hybrid.jsonl` | 3,000 / 300 | Same records | Weak spans pruned by heuristics (stopwords, negation regex); 249/3,000 changed | Called "verified", but no LLM or human check |
| `data/selector_gold_curated_test.jsonl` | 107 (subset of the 300 test) | Same | Gemini quotes + lexical union | Called "gold"; LLM-labelled, not human-checked |
| `data/summarization_pilot_500.jsonl` | 500 | Asclepius + template-injected identifiers | Synthetic profile | Exact by construction |
| `data/summarization_pilot_llm_injected.jsonl` | 100 | Notes rewritten by Qwen2.5-3B with invented identifiers | Synthetic profile | Silver (string matching) |
| `data/privacy_fixtures.jsonl` | 36 notes, 165 spans | Hand-built generator | Exact PHI spans | Exact, but tiny |
| MIRAGE (MedQA, MedMCQA, PubMedQA, BioASQ, MMLU-Med) | 7,663 questions | Public benchmark | Answer keys | Real |
| `rag-mini-bioasq` | 4,714 questions, 40,221 articles | Public, derived from BioASQ 11 | Gold article IDs | Real, article-level |

Splits are patient-disjoint everywhere we checked. Asclepius has one note per patient ID, so "patient-partitioned"
is per note.

## Results by workstream

Status: **holds** = backed by files and robust enough to cite; **weak** = backed, but small n, no CI, or circular;
**not supported** = the claim doesn't match the files.

### 1. Gateway and joint routing (Ishaan)

| Claim | Evidence | Status |
|---|---|---|
| Gateway built: redact → select → route local/cloud, post-audit, hash-chained audit log | `src/gateway/gateway.py`, `reports/gateway_audit_trail.jsonl` (10 entries) | Built, demo only |
| "Fail-closed" post-generation audit | 2 of 5 cloud entries failed the audit (`'NoneType' … strip`), and the text was returned anyway; `gateway.py` never blocks on the post-audit. 3 of the 5 local entries are a placeholder string, not generations | **Not supported** |
| Joint routing beats routing or de-identification alone | No System A–E run, no cost analysis | **Never tested** |

### 2. Redaction / privacy

| Experiment | Key numbers | Status |
|---|---|---|
| Ishaan: Qwen2.5-3B summaries of the 100 LLM-injected notes, leakage for full / section / redact / both (`neural_4gpu_…_llm_injected_summary.json`) | 54% / 42% / **0%** / **0%** | **Weak (circular).** The redactor and the leak check use the same profile dictionary, so 0% is true by construction. An unreported run on template-injected notes gave 15% / 2% / 0% / 0% |
| Anivarth: five redactors on 36 exact fixtures (`anivarth:reports/privacy_exact.json`) | Recall: Presidio+clinical patterns 0.985, Presidio stock 0.837, pyDeid 0.821, profile-assisted 0.662, regex 0.342. pyDeid precision 1.0 | **Holds, small n.** Presidio+clinical alters protected clinical text (preservation 0.889) |
| Same on the 100 injected notes (silver, recall only) | Presidio+clinical 0.938, profile-assisted 0.878, Presidio stock 0.875, pyDeid 0.559 | **Weak.** The clinical patterns (`KMC-` MRNs) match the generator's format; there is no held-out privacy split |
| Anivarth: Qwen output-leak pilot | Stopped at 88.1 °C CPU before any output | **Not run** |
| Anivarth: Laya fine-tuned as a redactor (`laya_privacy_*_comparison.md`) | Fixtures F1 0.593 → 0.881. On injected notes, recall **0.600 → 0.302** and residual identifiers 0.601 → 0.761 | **Holds as a negative**: the gain doesn't transfer, and the author says it is unsafe. Threshold 0.5 was never calibrated (the spec required it); no Presidio/pyDeid comparison |

### 3. Evidence selection (minimization)

Span F1 against the weak lexical labels, 300 test patients unless noted:

| Selector | F1 | Recall | Reduction | Source | Status |
|---|---:|---:|---:|---|---|
| Full note | 0.350 | 1.0 | 0% | `ishaan@ebcef30:reports/selector_evaluation_summary.json` | Holds |
| Lexical keyword | 0.503 | | | same | Holds |
| PubMedBERT selector (Ishaan) | **0.651** | 0.772 | 71.2% (chars) | same. **Only in history**; overwritten at `882e250` | Holds, but rerun to restore the file |
| Laya base (Anivarth) | 0.487 | 0.673 | 64.2% (tokens) | `anivarth-laya-minimization:reports/laya_minimization_comparison.md` | Holds |
| Laya fine-tuned | 0.605 | 0.772 | 67.8% (tokens) | same | Holds. Still below PubMedBERT, which the report doesn't say |
| PubMedBERT hybrid-retrained, 107 curated | **0.672** (README claims 0.7062) | 0.776 (README claims 0.8252) | 69.2% | `ishaan:reports/eval_hybrid/selector_evaluation_summary.json` | **README row not supported.** On the same 107 patients, the original selector scores F1 0.6815, so the retrain is not better (our CI −0.036 to +0.016) |

Other selection issues:
- The "hybrid consensus is best" result (README §9) scores strategy C against itself: C *is* the gold set, so F1 = 1.0 by construction. Several §9 numbers also differ from the results file.
- The README span-alignment table (§5, "N=400") doesn't match its files (600 samples, different columns).
- The Laya thresholds fell back to max-F1 because no threshold reached the 0.75 recall target. The fine-tune used batch 2,048 instead of the planned 4,096. Neither is reported.
- The Laya report says base and tuned "each produced one empty selection". The file shows base 0 and tuned 3.

### 4. Downstream QA on minimized notes (does selection keep the answer?)

| Experiment | Token F1 | Status |
|---|---|---|
| Ishaan, Qwen2.5-3B, first 100 test patients (`downstream_qa_summary.json`) | Full 0.5375, section 0.5336, PubMedBERT selector 0.5478 (68.6% fewer tokens) | Selector ≈ full note (our CI for F1 −0.015 to +0.035). Entity recall +3.9 pp (CI +0.3 to +7.4) |
| Anivarth, Qwen2.5-3B, 300 test patients (`laya_downstream_qa_full.json`) | Full 0.5289, section 0.5202, Laya tuned 0.5071, Laya base 0.5012 | Tuned vs base +0.006 (our CI −0.009 to +0.021); **tuned Laya is below the rule-based section minimizer**, which the report omits |
| Ishaan: hybrid selector, N=30 (README §10) | | **No results file** |
| Ishaan: "98% dosage recall" (README, slides) | 98 of 100 notes have no dosages and score 1.0 by default (`clinical_fact_evaluator.py`) | **Not supported** |

**What holds:** selection cuts the context by about two thirds and costs roughly 0–2 points of token F1 against
the full note. No selector has *improved* downstream answers significantly.

### 5. Retrieval / RAG

| Experiment | Key numbers | Status |
|---|---|---|
| Vikesh: MedRAG reproduction, Qwen2.5-3B, 500 MIRAGE questions (`rag_mirage_check.md`) | No retrieval 0.558; BM25 k=5 0.480; k=32 0.498 | Holds (pipeline check) |
| Vikesh: Laya trained on Qwen passage-"usefulness" labels, all of MIRAGE (`rag_laya_eval.md`) | Laya rerank 0.458 vs BM25 0.483 vs no retrieval 0.537; Laya AUC on held-out labels 0.511 | **Holds as a negative.** The labels were noise: unrelated passages scored as "useful" 13% of the time vs 15% for real candidates |
| Anivarth: pretrained Laya reranking MedCPT top 100, rag-mini-bioasq, 3,836 questions (`reports/retrieval/test.json`) | Recall@10 0.442 → 0.355; AP@10 0.428 → 0.297 | **Holds as a negative.** Single prompt; the corpus is probably built around the gold articles |
| Vikesh: repaired prompt, Qwen3.5-4B, all of MIRAGE, two question orders (`reports/rag_reader_fix.md`, uncommitted) | Retrieval −0.4 pts (CI −1.5 to +0.7); an answer-aware rerank of BM25 top 50 gains only +0.5; passages naming a wrong option cost −3.2 | **Holds; pre-registered clear negative** |

## What is actually established

1. A learned evidence selector (PubMedBERT, or Laya after fine-tuning) beats rules on span overlap with the weak
   labels and cuts about 65–70% of the note.
2. That cut barely changes downstream QA with Qwen2.5-3B: neither a significant gain nor a large loss.
3. Presidio with clinical patterns has the highest redaction recall on our synthetic data. pyDeid is the most
   precise.
4. Laya fine-tuned for redaction doesn't transfer to LLM-written notes.
5. Textbook RAG doesn't help small local readers, and Laya reranking makes it worse in every setup we tried.

## Claims to stop citing (README / slides)

- "Verifiable zero leakage" for redaction: circular metric.
- "98% dosage recall": default scores for notes with no dosages.
- Hybrid-retrained selector F1 0.7062 / recall 0.8252: no results file; the actual file gives 0.6716 / 0.7764.
- "Hybrid consensus is the best supervision": compared against itself.
- Gateway "fail-closed": the post-audit doesn't block.
- Slide "Exp 2 (N=300)": shows the N=100 numbers.
- Keep Presidio "because it has the best values" (Anivarth slide 5): depends on the metric; pyDeid has the higher F1
  on the fixtures.

## Never done

- The System A–E comparison, cost/latency trade-off, and joint routing evaluation: the project's actual hypothesis.
- External validation on real notes (n2c2 2018 was planned).
- Human-checked labels for evidence or PHI.
- Anivarth's output-leak pilot and his CPU QA run (thermal stops), and `reports/comparison.md`.
- Downstream QA with a stronger or cloud reader. Every QA run used Qwen2.5-3B.

## Recurring problems

- Numbers in READMEs and slides that no results file backs, and result files overwritten by later runs (the N=300
  selector results survive only in git history).
- Metrics that can't fail: leak checks that share the redactor's dictionary, gold sets scored against themselves,
  default 1.0 scores.
- Single runs without confidence intervals; greedy vLLM output changes by about 10% of answers from batch order
  alone.
- Hard-coded personal paths (`/home2/ishaan.karan/…`, `/home2/anivarth/…`) and missing artifacts: the selector
  weights, the hybrid checkpoint and the Gemini cache are not in git.
- No shared `main`: each branch re-imports the others' files at different commits.
