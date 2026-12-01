#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.cache/huggingface" PYTHONPATH="$PWD" USE_TF=0 TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m pytest tests/test_laya_execution.py tests/test_laya_training_data.py tests/test_laya_run_state.py -q
.venv/bin/python scripts/prepare_laya_minimization.py
LAYA_MODEL=$(.venv/bin/python -c 'import json; print(json.load(open(".cache/models.json"))["laya"])')
.venv/bin/python scripts/run_laya_selection.py --dataset data/selector_val.jsonl --model-path "$LAYA_MODEL" --limit 3 --output reports/laya_base_smoke.json
.venv/bin/python scripts/train_laya_medical.py --base-path "$LAYA_MODEL" --output checkpoints/laya_minimization_smoke --smoke
.venv/bin/python -m pytest -q -m 'not integration'
