# Mention-based EMR selector

This is the end-to-end implementation following the [grounding pilot](../reports/kg/mention-grounding-v1/README.md). It is separate from the historical whole-sentence SapBERT CLI and from the frontend. The [study protocol](../docs/kg-mention-plan.md) and [RESULTS.md](../RESULTS.md) distinguish development, independent evaluation and qualification; an available policy is not automatically a qualified policy.

The CPU stage detects clinical mention candidates and abbreviations, preserves source offsets and attaches context, time and action attributes. The GPU stage encodes mention names with the supplied SapBERT/CUI index, matches sentence concept sets against direct and one-hop query concepts, and combines those scores with lexical coverage. Source sentences are returned in original order. Alternative CUI weights are retrieval features, not calibrated entity-link probabilities or patient diagnoses.

## Setup

Keep the CPU NLP environment separate from the existing GPU environment. This avoids changing the frozen GPU NumPy/model stack to accommodate spaCy. On Ada:

```bash
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.10 .venv-mentions
uv pip sync --python .venv-mentions/bin/python requirements-mentions.lock
# The GPU .venv uses requirements-kg.lock and the existing pinned model cache.
```

Extraction tests ran with Python 3.10.19 locally; the Ada CLI worker environment is Python 3.10.20, spaCy 3.7.5, scispaCy 0.6.2 and the model archives 0.5.4. The exact archive hashes and package versions are in the lock. `spacy.require_cpu()` prevents the NLP worker from using a GPU. The standalone GPU CLI checks SLURM before loading GPU resources. Batch drivers require a verified RTX 2080 Ti and reject other devices before CUDA loads. No 4090 or Blackwell is needed.

## Select context

Inside an Ada RTX 2080 Ti allocation, run from the repository root:

```bash
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
.venv/bin/python scripts/kg_mention_cli.py \
  --cpu-python .venv-mentions/bin/python \
  --note clinical-note.txt --question 'Why was metformin stopped?' \
  --artifacts artifacts --policy conservative65 --output selection.json
```

Replace `--note` with `--emr patient.json` for the original legacy structured-EMR adapter. Structured offsets refer to the canonical typed-section projection. The original JSON is unchanged. A policy is explicit so exploratory settings cannot silently become a production default. Outputs refuse to overwrite existing files.

**Pass only `selection["context"]` to the reader.** Output also contains selected source spans, token counts, selected mention/context annotations, selected typed-record attributes, selected retrieval diagnostics and model/source hashes. It does not copy the original full note or annotations for unselected mentions into the result. Candidate concepts and context flags still need clinical validation; absent flags mean no rule fired. The selector does not reconstruct a definitive current medication list. Typed input retains complete original records, including raw status/dose/start/end/stop fields; prose input retains clinical sentences. This protects nested headings and multi-sentence medication/discharge fields.

Pure broad requests such as “show my medications” retain all explicitly headed requested sections, reporting budget overflow when necessary. With no reliable requested headings the broad fallback returns the full record and an explicit reason. This preserves evidence conservatively and can provide no reduction for that request. Specific-query ranking is not a clinical completeness guarantee.

The frozen `conservative65` passed the predeclared **aggregate** confirmation criterion on 2,000 new records. The [complete results](../RESULTS.md) explain the subgroup failures and the statistically similar CUI-free control.

| Request | Behavior |
|---|---|
| Explicit record category, such as medications | Return the requested typed records or reliably headed sections. |
| Whole record | Return the original record in full. |
| Broad abbreviation list | Retain the full source conservatively. |
| Specific abbreviation | Use the original 65% surrounding-context ranking path; retain the full source if the literal is missing. |
| Other clinical question | Use concept, graph, lexical and section scores with a 65% budget. |

All 11 original record categories are supported. A full-record fallback is recorded explicitly and provides no reduction for that request.

## Reproduce the evaluation

The versioned cohort lock contains 400 development patients and 2,000 new confirmation patients, with source revision and exclusions. The [original dataset](https://huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes/tree/52af6897eb1bf275a8937ae54bf42da381fe9421) is pinned; selected raw notes/references are versioned for reproducibility. Rebuilding existing locks intentionally fails.

```bash
.venv-mentions/bin/python scripts/kg_mention_eval.py init --run reports/kg/new-run
.venv-mentions/bin/python scripts/kg_mention_eval.py cpu \
  --run reports/kg/new-run --role development --artifacts artifacts
sbatch scripts/kg_mention_eval.slurm reports/kg/new-run development
```

Only after a candidate passes the development gate and writes `frozen.json`:

```bash
.venv-mentions/bin/python scripts/kg_mention_eval.py cpu \
  --run reports/kg/new-run --role confirmation --artifacts artifacts
sbatch scripts/kg_mention_eval.slurm reports/kg/new-run confirmation
.venv/bin/python scripts/kg_mention_audit.py \
  --run reports/kg/new-run --role confirmation
```

The final driver `scripts/kg_mention_confirm.slurm` adds a development reproducibility audit and real CLI checks before preparing confirmation inputs, then audits the complete confirmation outputs. It can be submitted with `--dependency=afterok:DEVELOPMENT_JOB_ID`; a failed development freeze cannot launch confirmation. All live launchers source `scripts/kg_require_2080.sh`, which requires a SLURM allocation and an RTX 2080 Ti before GPU work; 1080s and every other GPU family are rejected.

The final audit runs after inference, recomputes raw scores and tokenizer counts, checks source spans and every summary field, and checks the verdict. It uses the same scoring/bootstrap helper as evaluation, rather than a separately implemented metric. Reports refuse incomplete patient/method matrices. Identical prompts are deduplicated within a run. Cache checks reject different recorded reader signatures; the full CUDA/driver identity is not part of that signature.

Run local regression checks with the CPU environment:

```bash
.venv-mentions/bin/python -m pytest tests/test_kg*.py -q
```

The actual five-case GPU CLI check is `scripts/kg_mention_cli_smoke.py RUN CPU_PYTHON` inside an allocation. It checks both input formats, broad medication selection, repeated dated laboratory observations and negative evidence. These are synthetic functionality checks, not a broad clinical benchmark.

## Published versus reviewed code

The published confirmation uses the source snapshots under `reports/kg/20261110-mention-v3/source/`, as originally committed at `f4893bb`. The pre-push review adds loading/hardware guards, annotation fixes and extra structured date attributes. The selection math is unchanged, and cached-feature context parity passes; a new full GPU evaluation of those review changes was not performed.

Use the publication-normalized source snapshots for a portable replay with trusted artifacts. Byte-exact original execution records are retained only in the private local archive. Initialize a new output directory when evaluating the current reviewed code. Existing frozen manifests deliberately reject changed prediction sources. See [the review record](../reports/kg/review/REVIEW.md) for the compatibility evidence and limits.
