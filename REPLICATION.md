# Replication guide

There are two ways to check our results.

1. **Verify from saved outputs (CPU only, minutes).** Every model call behind the papers is saved in this
   repository: generations, per-question scores and the evaluation JSON each table was built from. The evaluation
   scripts recompute every number from these files without a GPU.
2. **Rerun the models (GPU).** Download the models and data, then rerun any experiment from scratch.

All experiments use synthetic or fictional patients only. No real patient data is needed or used.

## 1. Environment

- Linux, Python 3.11 or newer.
- GPU runs used NVIDIA GPUs with 11 GB each (RTX 2080 Ti / GTX 1080 Ti); Qwen3.5-9B in float16 fits on four of
  them, or on one 24 GB card. CPU-only evaluation needs about 8 GB RAM.

```bash
python -m venv .venv && source .venv/bin/activate
# Gateway, per-patient privacy and audit experiments (experiments/01 and 02)
pip install -r experiments/01-local-first-gateway-and-disclosure-rounds/requirements-lh.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128
```

Each other experiment folder pins its own dependencies:

| Folder | Dependencies |
|---|---|
| `01-local-first-gateway-and-disclosure-rounds` | `requirements-lh.txt` |
| `02-patient-level-privacy-and-generalised-evidence` | same as 01; round 27 (MediPhi) used `transformers==5.3.0`, `numpy==1.26.4`, `accelerate==1.13.0` |
| `03-session-privacy-and-delegation` | see its `README.md` and `SYSTEM.md` |
| `04-evidence-selector` | `requirements.txt` |
| `05-kg-mention-selection` | `requirements-kg.lock`, `requirements-mentions.lock` |
| `06-deidentification-and-retrieval` | `requirements.lock`, `requirements-experiments.txt`, `requirements-retrieval.txt` |

## 2. Data

```bash
bash scripts/download_data.sh                 # writes ./data (override with DATA_DIR=...)
export LH_DATA=$PWD/data/longhealth/benchmark_v5.json
export SH_DB=$PWD/data/synthetic-hospital/benchmark_v1.3.db
```

| Dataset | Source and pinned revision | Used for |
|---|---|---|
| LongHealth v5 | `kbressem/LongHealth` @ `47992227` | gateway accuracy, disclosure accumulation, inference, abstention |
| Synthetic Hospital v1.3 | `sparkcpark/synthetic_hospital` @ `911f34c4` | gateway confirmations, re-identification registry (1,268 patients), the fix |
| Asclepius synthetic notes | `starmpcc/Asclepius-Synthetic-Clinical-Notes` @ `52af6897` | evidence selection, delegation, context and scale |
| MedQA (USMLE, 4 options) | `GBaker/MedQA-USMLE-4-options` @ `0fb93dd2` | routing, model-side methods |
| MIRAGE, PubMedQA | `Teddy-XiongGZ/MIRAGE`, `pubmedqa/pubmedqa` | retrieval, routing, calibration |

## 3. Models

```bash
bash scripts/download_models.sh core    # Qwen3.5-2B, Qwen3.5-9B, MediPhi-Instruct (~25 GB)
bash scripts/download_models.sh all     # plus Qwen2.5 0.5–32B, Llama 3, Gemma 3, PubMedBERT, SapBERT
```

| Role | Model |
|---|---|
| Local (on-site) model | `Qwen/Qwen3.5-2B` @ `15852e8c` |
| External model and first attacker | `Qwen/Qwen3.5-9B` @ `c2022362` |
| Second attacker family | `microsoft/MediPhi-Instruct` |
| Model-scale studies | Qwen2.5 (0.5B–32B), Llama 3.2 1B/3B, Llama 3.1 8B, Gemma 3 1B/4B/12B |
| Evidence selector, mention linking | PubMedBERT, SapBERT |

## 4. Reproducing each result

### Gateway accuracy and per-patient disclosure (`experiments/01-local-first-gateway-and-disclosure-rounds`)

Rounds 2–20. Each round's generations and evaluation are saved under `reports/draft-retrieval/round<N>/`;
the study write-up is `reports/disclosure-gateway/STUDY.md` and `disclosure-gateway-report.md`.

```bash
cd experiments/01-local-first-gateway-and-disclosure-rounds
# Recompute a round's evaluation from its saved outputs (CPU):
python scripts/round13_eval.py reports/draft-retrieval/round13 "$SH_DB"     # gateway confirmation, Table 6
python scripts/round16_eval.py reports/draft-retrieval/round16 "$SH_DB"     # re-identification
# Rerun a round's generations (GPU):
export LOCAL_MODEL=$PWD/../../models/Qwen3.5-2B CLOUD_MODEL=$PWD/../../models/Qwen3.5-9B LH_OUT=$PWD/out
python scripts/draft_retrieval.py <stage>    # stages: local2b, conf, contrast, dshift, redact, sh, sh6, fresh2, ...
```

`scripts/orx_run.sh` is the cluster launcher the rounds were run with; `experiment.env` records the last stage.

### Audit reliability and the generalised-evidence fix (`experiments/02-patient-level-privacy-and-generalised-evidence`)

Rounds 21–27 and the weak-reader gateway. `README.md` in that folder maps every run ID to its script and log.

```bash
DATA_DIR=./data bash scripts/setup_paths.sh   # links data and saved run outputs to the paths the scripts expect
cd experiments/02-patient-level-privacy-and-generalised-evidence/disclosure_pilot
python r26.py                                  # string attackers on all payloads (CPU) — audit table
CLOUD_MODEL=../../../models/Qwen3.5-9B python r25.py              # the fix in the weak-reader gateway (GPU)
ATTACKER_MODEL=../../../models/MediPhi-Instruct python r27.py     # MediPhi attacker (GPU, ~8 h on 4×11 GB)
python budget_sweep.py                         # privacy–utility frontier (GPU)
```

The paper figure is rebuilt from its committed data with `python papers/generalised-evidence/figs/tradeoff.py`
(`tradeoff.csv` holds the measured points, extracted from the run logs by `extract_tradeoff.py`).

### Components, context, routing (`experiments/03` to `07`)

Each folder keeps its original `README.md` (and `SYSTEM.md` / `EXPERIMENTS.md` where present) with its own run
commands; every report cited in the presentation is committed under that folder's `reports/`.

## 5. Statistics

All intervals are patient-clustered bootstrap 95% CIs (2,000 resamples) of paired differences. Decoding is greedy at
batch size 1, which we verified gives identical answers across reruns (batched decoding did not).
