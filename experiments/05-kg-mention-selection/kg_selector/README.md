# Knowledge-graph clinical context selector

Independent of the Robert web backend. Inputs are a clinical question and either a prose note or the original legacy JSON/Ruby-style EMR. Output is original record text with source offsets and feature scores, not a generated summary or answer. Models and large `.pkl` files stay outside Git.

The new implementation retains SapBERT CUI search and the SNOMED graph, adds deterministic validated extraction, bounded confidence-weighted graph traversal, direct semantic and lexical anchors, and whole-sentence token budgets. It preserves repeated dated observations instead of deduplicating lab names. When requested headings are detected, pure broad requests return only those sections, retaining all of them even above budget. With no heading match, ranked retrieval is the fallback. Heading detection on prose is approximate; it is not clinical section annotation.

## Run on Ada

Stage this repository under `~/kg-emr-selection` and place the three trusted legacy `.pkl` files under its `artifacts/` directory. Verify their SHA256 hashes against `kg_selector/artifacts.json`. The historical-study SLURM scripts target RTX 2080 Ti node `gnode074`; the current mention-study drivers target RTX 2080 Ti node `gnode070`. All live launchers verify RTX 2080 Ti before inference. Both use partition `u22`, account `research`, QoS `low`. Change the node only after checking its GPU. GPU stages reject RTX 4090, Blackwell, missing CUDA, and runs outside SLURM.

From the remote checkout, create `logs/` before submitting `sbatch scripts/kg_setup.slurm`. Setup uses a separate Python 3.12 environment and `requirements-kg.lock`, captured from the actual experiment: PyTorch 2.11.0 with CUDA 12.6, Transformers 5.5.4, FAISS-CPU, NetworkX and all scoring dependencies. A dry-run sync against the running environment confirmed no changes. Models download by pinned revisions at first use. A CPU-only laptop can run the tests with `uv run --python 3.12 --with numpy --with pytest pytest -q tests/test_kg.py`.

Within an Ada GPU allocation:

```bash
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
.venv/bin/python -m kg_selector \
  --note clinical-note.txt --question 'Why was metformin stopped?' \
  --artifacts artifacts --extractor qwen25 --fraction 0.65 --output selection.json
```

For a structured record replace `--note clinical-note.txt` with `--emr patient101.json`. Offsets then refer to the canonical typed-section projection, not the original serialized JSON. Values and dates are included. The output records the input format. Existing output files are never overwritten.

The example budget/model match the development choice in `reports/kg/20261110-kg-budget/frozen.json`. The relative score cutoff is zero; whole-sentence token budgeting controls the retained size. See `RESULTS.md` for the completed evaluation and its limits. Retrieval alone does not remove identifiers or establish that omitted clinical details are safe to discard.

The first policy and the independently evaluated refinement did not pass non-inferiority; see `RESULTS.md`. Experimental policies remain available through `--policy NAME`, mutually exclusive with `--fraction`, for reproducing those results. No default is promoted as qualified.

The separate [mention-grounding prototype](../reports/kg/mention-grounding-v1/README.md) uses CPU scispaCy/medspaCy extraction, per-mention SapBERT candidates on Ada, and an accepted-concept sentence matcher. It has its own environment lock and partial grounding audit. It is not wired into this historical CLI, and its downstream QA preservation is untested. The probe used a verified GTX 1080 Ti on `gnode020`; its driver includes a GPU-family allowlist before CUDA loads.

## Evaluation

Read `docs/kg-evaluation-plan.md`. `scripts/kg_eval.py` implements separate init, extract, features, contexts, answer, report and freeze stages. It verifies Ishaan's dataset hashes, prohibits held-out extraction before a frozen development choice, resumes completed patient records, and refuses incomplete/duplicate answer sets when reporting. Our selectors receive only question and note; reference answers are used only for evaluation. The saved PubMedBERT contexts were produced upstream with an additional benchmark task label. They replay that protocol under the common reader, not an identical-input selector ablation or a bundled checkpoint.

The evaluation outputs include per-patient extractions, feature scores, source spans, contexts, answers, metrics, source/model/artifact hashes and SLURM session metadata. `summary-*.json` contains stratified paired bootstrap intervals, per-task breakdowns, token share and severe answer-degradation counts. No cloud services, model routing, frontend, or conversation compaction are involved.
