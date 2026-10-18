# MedRAG reproduction check: Qwen2.5-3B on a MIRAGE sample

Purpose: confirm the retrieval pipeline behaves like MedRAG before using it to make usefulness labels.

## Setup

- Questions: 100 per MIRAGE task (500 total), chosen deterministically by SHA-256 of task/question id (`clinical_gateway.rag.mirage_sample`). MIRAGE commit `392943a`.
- Corpus: MedRAG "MedText" = Textbooks (125,847 snippets, HF `MedRAG/textbooks` @ `9c72838`) + StatPearls (384,068 snippets, chunked with MedRAG's own extractor from the current NCBI tarball, SHA-256 in `rag_sources_manifest.json`). MedRAG's paper had 301.2k StatPearls snippets; the NCBI archive has grown since.
- Retrieval: BM25 via the Anserini 0.22.1 jar that MedRAG's pinned pyserini 0.22.1 ships, called the same way (`DefaultLuceneDocumentGenerator`, k1=0.9, b=0.4); per-corpus search pooled by score; question-only queries; k=32.
- Reader: `Qwen/Qwen2.5-3B-Instruct` @ `aa8e725`, vLLM 0.32.0, greedy, max 1,024 new tokens, MedRAG's own `general_cot` / `general_medrag` prompts (commit `7599a72`).
- Hardware: one RTX 4090 (shared host), torch 2.13.0+cu130.

## Results (accuracy; unparsed answers in brackets, counted wrong)

| Condition | MedQA | MedMCQA | PubMedQA* | BioASQ-Y/N | MMLU-Med | Avg | Time | Prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CoT, no retrieval | 0.52 (0) | 0.44 (1) | 0.41 (0) | 0.75 (0) | 0.67 (0) | 0.558 | 13 s | 204 |
| MedRAG, BM25 MedText, k=32 | 0.41 (2) | 0.49 (5) | 0.27 (3) | 0.64 (3) | 0.62 (4) | 0.486 | 229 s | 6,392 |

Scores were recomputed from `rag_mirage_check_predictions.jsonl` with the final `parse_choice`, which also accepts `"answer_choice": Str(A)` and `Answer: C`; `rag_mirage_check_raw.json` holds the in-run numbers from the earlier parser. With n=100 per task, one task's standard error is about ±5 points.

## Reading

- The PubMedQA and BioASQ drops match MedRAG's Table 7: textbook and StatPearls passages do not contain the literature these questions need (GPT-3.5 lost 6 to 14 points on these tasks with the same corpora).
- MedQA differs: GPT-3.5 gained about 1.5 points from these corpora, Qwen2.5-3B lost 11 here. Thirty-two passages (about 6,400 tokens) may distract a 3B reader; this is the case a reranker that keeps fewer, better passages is meant to fix, and it needs checking with k=5 before labelling.
- Throughput: about 2.2 questions/s with 32 passages, so all 7,663 MIRAGE questions at k=32 take about an hour on the 4090.
