# Running the retrieval experiment

The comparison is retrieval-only: pinned upstream MedRAG MedCPT ranking versus the same top-100 candidates reranked by original pretrained Laya. No generated answer, medical fine-tuning, or hosted model is part of either arm.

## Current data scope

The official BioASQ14 download redirects to account login, and no registered gold export is available in this workspace. The initial runnable experiment is explicitly a **public BioASQ11-derived reduced-corpus pilot**, using `rag-datasets/rag-mini-bioasq` at revision `224a87f64a5c3a720b5bc627cf760f543b2f1e79`. It is not an official full-PubMed benchmark. Its source includes only article IDs, question text and reference answers, without official gold snippet offsets. Answers are discarded before inference. Do not report snippet F1 for this pilot.

Full MedRAG PubMed exceeds available shared worktree storage. Its corpus snapshot, persistent index location and official gold release must be established before full-corpus evaluation. Existing patient privacy or sentence-minimization data are not used as retrieval labels.

## Reproduce through SLURM

Run from this worktree. The wrappers use account `research`, partition `u22`, QoS `medium`. GPU jobs request one 2080 Ti, four CPUs, 12 GB RAM; CPU jobs request two CPUs and 8 GB. Setup creates an isolated environment that reads the existing installed CUDA packages without modifying the prior environments.

```bash
sbatch --output=logs/resource-probe-%j.log scripts/slurm/retrieval_cpu.sh scripts/retrieval_probe.py
# Wait for the resource probe to complete, then:
sbatch --output=logs/setup-%j.log scripts/slurm/retrieval_setup.sh
sbatch --output=logs/retrieval-unit-%j.log scripts/slurm/retrieval_cpu.sh -m pytest tests/test_retrieval.py -q
sbatch --output=logs/official-metrics-%j.log scripts/slurm/retrieval_cpu.sh scripts/verify_bioasq_metrics.py
# Wait for setup and checks before submitting inference:
sbatch --output=logs/retrieval-smoke-%j.log scripts/slurm/retrieval_gpu.sh --split development --limit 3 --output reports/retrieval/smoke.json
# Four concurrent single-GPU shards, gated on successful smoke:
sbatch --dependency=afterok:SMOKE_JOB_ID --output=logs/retrieval-array-%A_%a.log scripts/slurm/retrieval_array.sh
# Aggregate after the entire array succeeds:
sbatch --dependency=afterok:ARRAY_JOB_ID scripts/slurm/retrieval_cpu.sh scripts/aggregate_retrieval.py --inputs reports/retrieval/test-shard-0.json reports/retrieval/test-shard-1.json reports/retrieval/test-shard-2.json reports/retrieval/test-shard-3.json --output reports/retrieval/test.json
```

Preparation pins source/model revisions and saves raw/prepared file hashes in `reports/retrieval/preparation.json`. Blank corpus passages are quarantined and counted, with missing gold articles left in recall denominators. Exact duplicate question text is grouped and merged deterministically before the 20% development / 80% test assignment. These are our derived splits, not the official challenge's test partition.

MedCPT weights are pinned separately for query/article encoding. Upstream MedRAG `embed`, `construct_index`, and `Retriever.get_relevant_documents` are called directly. Local pinned paths prevent implicit model version changes, and precreated indexes prevent upstream automatic corpus/embedding downloads. MedRAG's `id_only` path avoids repeatedly reading the full corpus for each candidate.

Laya uses pretrained weights with SHA-256 `891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c`. Candidate abstracts are represented by deterministic, overlapping windows, at most 256 tokenizer tokens with a 32-token overlap. Windows are shortened when needed to fit the checkpoint's actual serialized limit; content is covered rather than silently truncated. Article score is the maximum window score. No gold label enters scoring. No threshold removes candidates. Ties preserve original candidate order. Score precision is FP32 and CUDA fallback is rejected.

## Interpretation and recovery

The baseline and Laya arms must have identical candidate IDs. Recall@100 therefore must be identical when there are exactly 100 candidates. An increase in MAP@10 or nDCG@10 indicates better ordering, not higher first-stage corpus recall. Gold-relative precision does not prove unannotated papers are irrelevant. Article-window max aggregation may favor longer abstracts and is documented as a limitation.

Document AP@10 uses `min(10, total gold articles)` as its denominator, matching the pinned official evaluator on hand-computed cases; uncapped AP@10 is reported separately. Official metric source revision is in `official_metric_verification.json`. Character-union snippet metrics in the unit tests are diagnostics only and are not presented as an official snippet score.

Per-query candidates and reranking results are durably checkpointed in SQLite under `.cache/retrieval/progress/`. Rerun the identical command to resume; successful queries are preserved and errors can retry. Configuration/source/input mismatches reject reuse. Completed reports contain all expected question denominators, explicit errors, query-paired confidence intervals, timings and a compressed per-query prediction artifact. A partial cohort or any failed pair cannot claim complete.

The four-GPU array assigns query position modulo four to independent workers (959 test questions each). Each worker has its own output and SQLite files. The successful smoke job creates the shared index before workers start. The array refuses to start without its index identity marker. Aggregation checks matching protocols, all four shard indices, no duplicated questions, and exact coverage of the declared test cohort. Overall metrics and paired confidence intervals are computed from all individual questions rather than averaged shard scores.

Import a registered official export later without feeding gold into the retriever:

```bash
sbatch scripts/slurm/retrieval_cpu.sh scripts/import_bioasq_gold.py --input /path/to/official-gold.json --corpus /path/to/frozen-corpus.jsonl
```

That command imports queries and gold separately, audits corpus coverage, and retains original snippet annotations. It does not by itself run the official snippet benchmark. Before that stage, verify article sections and offsets against the independently obtained source text and define matched snippet candidates for both arms.

Sources: [MedRAG](https://github.com/gzxiong/MedRAG), [MedCPT](https://github.com/ncbi/MedCPT), [BioASQ datasets](https://participants-area.bioasq.org/datasets/), [public pilot dataset](https://huggingface.co/datasets/rag-datasets/rag-mini-bioasq), [official evaluator](https://github.com/BioASQ/Evaluation-Measures).
