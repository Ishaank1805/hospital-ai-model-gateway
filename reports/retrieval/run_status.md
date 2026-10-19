# BioASQ-derived retrieval pilot: launch record

Branch: `anivarth/expeirment/benchmarking-retreival`.

Prepared 40,221 articles and 4,714 unique questions: 878 development and 3,836 test. All gold article IDs exist in this reduced corpus. This is a public BioASQ11-derived pilot, not full PubMed or official snippet evaluation.

| SLURM job | Purpose | Observed status at launch |
| --- | --- | --- |
| 26923 | Dependencies, pinned data and model preparation | Completed |
| 26925 | MAP parity with pinned official BioASQ evaluator | Completed, matched |
| 26954 | Seven integrity tests including Unicode record regression | Completed, all passed |
| 26955 | Three development questions, shared corpus indexing and two-arm smoke | Running, MedCPT corpus indexing |
| 26957 | Four single-GPU test shards, 959 questions each | Submitted after successful 26955 |
| 26958 | Validate and aggregate the four test shards | Submitted after successful 26957 |

Earlier smoke job 26931 failed before inference: the JSONL reader used Unicode `splitlines`, which split separators embedded inside valid article text. It now iterates physical records. Regression job 26947 still observed the prior implementation; subsequent job 26954 passed all seven tests. Blocked GPU retry 26948 was cancelled and replaced by 26955.

No comparison results were available at this launch record. Live scheduler status and output reports take precedence over this static record. Array concurrency is four, with one RTX 2080 Ti requested per task; actual placement is controlled by SLURM. All executable workloads use SLURM.
