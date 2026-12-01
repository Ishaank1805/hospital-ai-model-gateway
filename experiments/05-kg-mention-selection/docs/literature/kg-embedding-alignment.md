# Supplied embedding-index compatibility

2026-11-10. The [official SapBERT model card](https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext/blob/090663c3ae57bf35ffe4d0d468a2a88d03051a4d/README.md) recommends the last-layer CLS representation for biomedical entity names. legacy instead uses `pooler_output`. Changing the query representation without checking the precomputed index would be unsafe for retrieval correctness.

The user-supplied index was tested directly on Ada RTX 2080 Ti, with the revision-pinned SapBERT model, on 100 vocabulary CUIs chosen by SHA256(CUI) order independently of the clinical QA cohorts. For each, the shortest name in the supplied vocabulary was encoded and searched against the supplied precomputed FAISS index. This is an index alignment check, not a clinical retrieval or QA benchmark.

| Representation | Same-CUI recall@1 | Same-CUI recall@10 | Mean highest cosine |
|---|---:|---:|---:|
| Pooled | 0.87 | 0.97 | 0.9455 |
| Last-layer CLS | 0.00 | 0.00 | 0.1475 |

Raw results: `reports/kg/embedding-integrity.json`; runner: `scripts/kg_embedding_smoke.py`; Ada job 66974, node gnode074. Pooled representations are retained for this particular index. This is evidence of compatibility with these artifacts, not a claim that pooling is generally better than CLS or that the index has known construction provenance. A CLS-based implementation would need a matching rebuilt index and its own validation.

Graph inspection on the same node, job 66971, found a NetworkX DiGraph with 407,288 nodes and 3,439,420 edges. Its relation labels use spaces, matching legacy's diagnostic relation allowlist. The original artifact hashes are pinned in `kg_selector/artifacts.json`. No clinical answer labels were used for this check.
