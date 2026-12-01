# BioASQ retrieval: MedRAG versus pretrained Laya

Branch: `anivarth/expeirment/benchmarking-retreival`, from completed experiment infrastructure at `6060835`. Scope: retrieval evaluation only. No LLM answering, hosted clinical inference, training, or routing changes.

## Fixed comparison

Arm A is the pinned upstream MedRAG MedCPT retriever. Arm B reranks the identical top-100 article candidate pool using the original English Laya checkpoint (`7b928d828b7b0e022f929d9bd2e44165aa270148`), never a medical minimization or privacy fine-tune. No relevance threshold is used. Report Recall@10/50/100, precision@10, MAP@10 with the explicitly declared denominator, and binary nDCG@10. Unjudged articles count as non-gold for scoring, not as medically disproven. Candidate recall is an immutable ceiling shared by the arms.

## Ownership and artifacts

- Preparation CLI owns downloads, pinned source/model revisions, canonical article/question IDs, development/test groups, and corpus coverage. Corpus and supervised questions are separate files; answers and gold snippets never enter retrieval inputs.
- Pure metrics own document scoring, section-aware union-character snippet overlap, and paired confidence intervals. Custom diagnostic metrics remain named separately from official BioASQ evaluator outputs.
- Candidate retrieval owns one immutable candidate artifact keyed by corpus/query/config hashes. Laya reranking consumes this artifact; it cannot add or remove candidate IDs. Long abstracts use deterministic overlapping windows and max aggregation, with explicit no-truncation checks.
- Runner owns atomic per-query progress, retries, manifests, failure accounting, and paired reports. Partial or failed runs cannot report complete.
- SLURM wrappers own all downloads, preparation, dependency setup, tests, model inference, and evaluation. Read-only Git/source inspection occurs on the login node.

## Data availability and scope

The official BioASQ14 training link requires registration. Locate an already authorized local gold JSON or an openly distributed, attributed release; do not bypass authentication. Full evaluation requires the raw document/snippet annotations and a declared PubMed snapshot. Never synthesize the searchable corpus from gold snippets: that leaks the evaluation annotation into candidate construction.

The full MedRAG PubMed corpus exceeds current free worktree capacity. A public BioASQ-derived reduced corpus may be used for a clearly labeled engineering pilot, with its own manifest and results, while full PubMed retrieval remains pending. No gold-selected corpus may be presented as full PubMed search. A reduced corpus can establish paired reranking behavior only within that corpus.

For an article-only derived release, snippet evaluation is unavailable rather than zero or inferred from article relevance. Official snippet scoring requires same document, matching section and source offsets; report unavailable gold coverage separately, and never normalize the denominator to only retrieved/available positives in the headline recall.

## Sequence

1. Discover accessible releases, pin all revisions, and audit coverage/storage.
2. Prepare a reproducible corpus, stripped query inputs, gold-only evaluation file, and stable duplicate-question grouped development/test split.
3. Verify document and snippet metrics on hand-computed cases through SLURM.
4. Build the shared MedRAG candidate pool and verify article encoder/query encoder parity with upstream behavior.
5. Run a small real-GPU paired smoke, then the full feasible declared cohort. Save every candidate and Laya score; no dropped failures.
6. Evaluate paired metrics with query-level bootstrap intervals and latency. Commit protocol, code, provenance and measured reports only on this branch.

## Architectural alternatives

Directly using upstream MedRAG over the full PubMed snapshot offers the best original-corpus comparability, but its automatic corpus and embedding downloads exceed available shared storage. A reduced public BioASQ corpus supports a reproducible initial experiment and real model verification, but cannot substantiate full-corpus performance. Implement an adapter around upstream retrieval primitives with explicit supplied corpus/index paths; avoid reimplementing the retriever or silently downloading an unpinned full index.
