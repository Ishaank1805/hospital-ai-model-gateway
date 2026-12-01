# MedRAG reproduction check: Qwen2.5-3B on a MIRAGE sample

Purpose: confirm the retrieval pipeline behaves like MedRAG before using it to make usefulness labels.

## Setup

- Questions: 100 per MIRAGE task (500 total), chosen deterministically by SHA-256 of task/question id (`clinical_gateway.rag.mirage_sample`). MIRAGE commit `392943a`.
- Corpus: MedRAG "MedText" = Textbooks (125,847 snippets, HF `MedRAG/textbooks` @ `9c72838`) + StatPearls (384,068 snippets, chunked with MedRAG's own extractor from the current NCBI tarball, SHA-256 in `rag_sources_manifest.json`). MedRAG's paper had 301.2k StatPearls snippets; the NCBI archive has grown since.
- Retrieval: BM25 via the Anserini 0.22.1 jar that MedRAG's pinned pyserini 0.22.1 ships, called the same way (`DefaultLuceneDocumentGenerator`, k1=0.9, b=0.4); per-corpus search pooled by score; question-only queries. k=5 uses the first 5 of the pooled top 32, which equals a k=5 retrieval under MedRAG's merge.
- Reader: `Qwen/Qwen2.5-3B-Instruct` @ `aa8e725`, vLLM 0.32.0, greedy, max 1,024 new tokens, MedRAG's own `general_cot` / `general_medrag` prompts (commit `7599a72`).
- Hardware: one RTX 4090 (shared host), torch 2.13.0+cu130.

## Results (accuracy; unparsed answers in brackets, counted wrong)

| Condition | MedQA | MedMCQA | PubMedQA* | BioASQ-Y/N | MMLU-Med | Avg | Time | Prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CoT, no retrieval | 0.52 (0) | 0.44 (1) | 0.41 (0) | 0.75 (0) | 0.67 (0) | 0.558 | 13 s | 204 |
| MedRAG, BM25 MedText, k=5 | 0.35 (8) | 0.49 (8) | 0.37 (2) | 0.60 (1) | 0.59 (5) | 0.480 | 48 s | 1,200 |
| MedRAG, BM25 MedText, k=32 | 0.43 (3) | 0.54 (3) | 0.32 (6) | 0.63 (1) | 0.57 (4) | 0.498 | 231 s | 6,392 |

With n=100 per task, one task's standard error is about ±5 points. An earlier run of the identical k=32 condition gave MedQA 0.41, MedMCQA 0.49, PubMedQA 0.27, MMLU 0.62: greedy vLLM output still varies with batch composition, so differences under about 5 points per task are not meaningful.

Per question against no retrieval: on MedQA, k=5 fixed 7 and broke 24 answers (k=32: fixed 12, broke 21); on MedMCQA, k=5 fixed 19 and broke 14 (k=32: fixed 21, broke 11).

## Reading

- PubMedQA and BioASQ drops match MedRAG's Table 7: textbook and StatPearls passages do not contain the literature these questions need.
- MedQA gets worse with retrieval for Qwen2.5-3B, and fewer passages is worse, not better (0.52 → 0.35 at k=5, 0.43 at k=32). This matches MedRAG's Figure 3 for small k on exam questions, but unlike GPT-3.5, Qwen does not recover above no-retrieval at k=32.
- Most unparsed MedQA answers at k=5 are refusals: Qwen states the answer is not in the documents and returns "None of the above". MedRAG's prompt asks it to answer *using the documents*, and a 3B model takes that literally when the passages are off-target.
- MedMCQA is the one exam task where passages help at both k.
- Throughput: about 2.2 questions/s with 32 passages and 10/s with 5, so all 7,663 MIRAGE questions at k=32 take about an hour on the 4090.

## Implications for the usefulness labels

- Probability scoring of the answer letters cannot refuse, so the refusal effect will not leak into labels, but it will affect any generation-based evaluation that uses MedRAG's prompt.
- BM25 passages fixed 7 of 100 MedQA answers at k=5. Positive single-passage labels on MedQA will exist but be rare; the 200-question labelling trial should confirm the rate before the full run.
