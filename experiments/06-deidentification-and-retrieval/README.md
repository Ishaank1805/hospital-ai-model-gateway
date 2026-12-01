# Hospital clinical LLM gateway — `anivarth`

This branch explores local privacy protection and task-specific evidence selection for a hospital LLM router. It implements Microsoft-origin Presidio, a clinical Presidio configuration, research-backed pyDeid, and Laya sentence selection. Reference code, datasets, and historical results come from `origin/ishaan` commit `ebcef30759c37311b1e5769d9f2b7db5ae749a19`.

## Components

- `clinical_gateway/privacy.py`: original profile-assisted/regex redactors, stock Presidio, clinical Presidio, and pyDeid adapters. Clinical Presidio adds contextual names and MRNs and preserves relative time expressions and numeric blood-pressure values.
- `clinical_gateway/selection.py`: Laya relevance scoring, full-note and lexical references, and an adapter for a genuinely trained PubMedBERT checkpoint. Laya retains whole source sentences under a common-tokenizer budget; it does not generate replacement facts.
- `clinical_gateway/pipeline.py`: sanitize the note and question locally before selection. Empty evidence produces abstention. This research pipeline does not approve external transmission.
- `clinical_gateway/benchmark_*.py`: input privacy, model-output privacy, evidence selection, and local downstream QA comparisons with manifests and per-patient results.
- `baselines/manifest.json`: immutable baseline commit, source paths, and SHA-256 hashes. Patient splits contain 3,000 training, 300 validation, and 300 test patients without overlap.

## Setup

Use Python 3.12 and a local virtual environment. The tested environment is recorded in `requirements.lock`; pyDeid and Laya are pinned to their source repositories. pyDeid requires the compatible spaCy 3.7 model, NumPy below 2, and setuptools below 81.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.lock
uv pip install --python .venv/bin/python -e .
```

Download only the pinned assets needed for a run:

```bash
HF_HOME="$PWD/.cache/huggingface" .venv/bin/python scripts/download_models.py --qa-pilot
```

The optional CPU QA pilot uses Qwen2.5-0.5B-Instruct. Its weights and the Laya weights are already cached on the development workstation. Do not download the 3B model on this space-constrained machine. `.cache`, `.venv`, and checkpoints are ignored by Git.

## Workstation constraints

Run CPU models sequentially, with no other benchmark/test/build workload alongside them. Each model command takes an exclusive file lock and defaults to one CPU thread. An in-process guard reads AMD/Intel CPU temperature sensors before sentence scoring and between generated tokens: pause at 75°C until 65°C, plus a 15-second rest after 30 seconds of work. It also stops at a sampled temperature of 85°C. It stops if cooling fails for 180 seconds or temperature sensors are unavailable. These sampled readings cannot guarantee that brief temperature peaks never occur. Wall latency includes cooling pauses.

No ROCm or large AMD GPU stack is installed. The currently detected Navi 10 GPU is outside AMD's supported Radeon/PyTorch hardware matrix; the project uses the existing CPU environment rather than installing an experimental multi-GB stack.

Use `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` for model commands. Avoid running a model command while another model run, installation, or test suite is active.

## Reproduce input privacy benchmarks

```bash
.venv/bin/python -m clinical_gateway.benchmark_privacy --dataset data/privacy_fixtures.jsonl --output reports/privacy_exact.json
.venv/bin/python -m clinical_gateway.benchmark_privacy --dataset data/summarization_pilot_llm_injected.jsonl --output reports/privacy_injected.json
```

The 36 controlled fixtures have exact annotations and clinical false-positive probes. The 100 injected notes use silver profile-match annotations: recall is meaningful for those known identifiers, but exhaustive precision/F1 is deliberately withheld. Reports distinguish whole-string leakage from partial identifiers left visible. pyDeid fails on two injected notes with invalid upstream offsets; failures are disclosed, and a paired common-success comparison uses the same 98 patients for all methods.

## Reproduce selection benchmarks

Use the Laya path printed by `scripts/download_models.py` as `LAYA_PATH`. Model revisions and actual tokenizer/configuration hashes are recorded in reports.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m clinical_gateway.benchmark_selection --dataset data/selector_val.jsonl --methods laya --limit 30 --laya-path "$LAYA_PATH" --output reports/laya_validation.json
.venv/bin/python scripts/calibrate_laya.py --scores reports/laya_validation.json --output reports/laya_calibration.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m clinical_gateway.benchmark_selection --dataset data/selector_test.jsonl --threshold 0.4 --limit 3 --laya-path "$LAYA_PATH" --output reports/selection_pilot.json
```

The existing 30-patient validation run predates thermal throttling and used four threads. Threshold 0.4 was selected on validation data only. No tested threshold attained 75% validation evidence recall; 0.4 achieved the best validation F1. Test sampling is deterministic and balanced across question answering, relation extraction, and temporal extraction. Omit `--limit` for all 300 test patients on an appropriate machine.

Original PubMedBERT weight tensors are not tracked in the reference branch. Historical paired metrics are explicitly labeled as archival comparisons, with different budget behavior and no comparable fresh latency. To run a fresh comparison after obtaining the trained weights, add `pubmedbert_fresh` to `--methods` and pass `--checkpoint`. Missing weights or classifier tensors fail; the adapter will never quietly benchmark a randomly initialized head.

## Local model-output and QA pilots

Run these one after another, after selection finishes:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m clinical_gateway.benchmark_privacy_outputs --limit 3 --output reports/privacy_output_pilot.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m clinical_gateway.benchmark_qa --selection-report reports/selection_pilot.json --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --limit 3 --privacy-first-laya-path "$LAYA_PATH" --output reports/qa_pilot.json
```

Output privacy checks known synthetic identifier aliases in generated summaries. QA uses identical model/prompt/generation settings across full notes, the original section minimizer, cached Laya selections, Laya followed by privacy, and privacy followed by fresh Laya selection. Reports include ROUGE, token F1, a labeled lexical term-recall proxy, input/output tokens, preprocessing and generation time, empty evidence, and generation-limit hits. Abstentions consume zero model tokens. Optional explicit token prices and compute rates produce estimates; without prices, monetary costs remain null.

These small CPU pilots do not reproduce the original Qwen2.5-3B GPU experiments, establish clinical safety, or validate a production router. Heuristic evidence spans and synthetic privacy fixtures need independently annotated clinical validation. Remaining work includes the full 3B privacy/clinical-fact benchmark, fresh trained PubMedBERT inference, and multi-model routing evaluation.

## Verification and sources

```bash
.venv/bin/python -m pytest -q
```

Sources: [Presidio](https://presidio.dataprivacystack.org/), [Laya](https://github.com/Dancing-coin/l-aya), [pyDeid implementation](https://github.com/GEMINI-Medicine/pyDeid), [pyDeid paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11752853/), [AMD hardware support](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html).

All work remains local on `anivarth`. No pushes or merges into other branches are part of this work.

## Completed results and unfinished experiments

The matched 100-note input benchmark measured 93.8% known PHI character removal for clinical Presidio versus 87.7% for the original profile-assisted redactor (+6.1 percentage points). Stock Presidio achieved 87.5%; the improvement comes from the clinical configuration. These silver labels do not establish exhaustive precision or output privacy. See [input results](reports/privacy_injected.json) and [controlled development fixtures](reports/privacy_exact.json).

The completed held-out Laya pilot contains only three patients, one per task, extracted from an interrupted 12-patient run. Laya evidence F1 was 0.341 versus historical PubMedBERT 0.552 on those same patients. Laya reduced tokens by 76.7%. This tiny comparison uses archived PubMedBERT results with different budgets and cannot establish a general winner. [Pilot results](reports/selection_pilot.json) contain the matched subset; [interrupted run](reports/selection_test.json) is explicitly incomplete.

The Qwen output privacy pilot stopped at a sampled 88.1°C during its first generation, without completed output metrics. Downstream QA was not started. No further model workloads will be run on this laptop under these conditions. The commands above are for future runs on suitable hardware, not evidence of completed experiments. See [output stop status](reports/privacy_output_pilot_status.json) and [QA status](reports/qa_pilot_status.json). The full original 3B output leakage and clinical-fact benchmark remains outstanding. No AMD GPU stack was installed.

## Full SLURM base/fine-tuned Laya experiments (2026-10-15)

See [EXPERIMENTS.md](EXPERIMENTS.md) for the new GPU workflow, split provenance, isolation and report semantics. The workstation constraints and pilot results above describe the historical CPU work; new workloads run only through SLURM. This task's code and results remain on `anivarth/laya-minimization`.
