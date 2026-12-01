# BioASQ-derived retrieval pilot: completed run record

Branch: `anivarth/expeirment/benchmarking-retreival`.

Prepared 40,221 articles and 4,714 unique questions: 878 development and 3,836 test. All gold article IDs exist in this reduced corpus. This is a public BioASQ11-derived pilot, not full PubMed or official snippet evaluation.

| SLURM job | Purpose | Final artifact status |
| --- | --- | --- |
| 26923 | Dependencies, pinned data and model preparation | Completed |
| 26925 | MAP parity with pinned official BioASQ evaluator | Completed, matched |
| 26954 | Seven integrity tests including Unicode record regression | Completed, all passed |
| 26955 | Three development questions, shared corpus indexing and two-arm smoke | Completed, 3/3 pairs |
| 26957 | Four single-GPU test shards, 959 questions each | Completed, all four reports complete, zero failures |
| 26958 | Validate and aggregate the four test shards | Completed, 3,836/3,836 pairs |

Earlier smoke job 26931 failed before inference: the JSONL reader used Unicode `splitlines`, which split separators embedded inside valid article text. It now iterates physical records. Regression job 26947 still observed the prior implementation; subsequent job 26954 passed all seven tests. Blocked GPU retry 26948 was cancelled and replaced by 26955.

All final reports have `complete: true`. Aggregate metrics are in `test.json`; source predictions and per-query metrics are retained in the four shard outputs. Array concurrency was four, with one RTX 2080 Ti requested per task. All executable workloads in this experiment used SLURM.

| Metric | MedRAG | MedRAG + pretrained Laya |
| --- | ---: | ---: |
| Recall@10 | 0.44214 | 0.35475 |
| MAP@10 (capped denominator) | 0.42799 | 0.29740 |
| nDCG@10 | 0.52788 | 0.40679 |
| Recall@100 | 0.62913 | 0.62913 |

Laya reranking reduced top-rank retrieval quality in this pilot. Paired bootstrap intervals for the MAP@10, nDCG@10, and recall@10 changes exclude zero. Identical recall@100 follows from the fixed candidate pool. These results do not evaluate the retrieval fine-tune on `vikesh/exp/laya-rag-utility`, which has its own MIRAGE downstream answer evaluation.
