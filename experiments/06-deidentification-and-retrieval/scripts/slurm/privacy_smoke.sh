#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MINIMIZATION_DIR=/home2/anivarth/tah_proj/hospital-ai-model-gateway/.worktrees/laya-minimization
mkdir -p .cache
if [ ! -e .venv ]; then ln -s "$MINIMIZATION_DIR/.venv" .venv; fi
cp "$MINIMIZATION_DIR/.cache/models.json" .cache/models.json
export HF_HOME="$MINIMIZATION_DIR/.cache/huggingface" PYTHONPATH="$PWD" USE_TF=0 TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m pytest tests/test_laya_privacy.py tests/test_privacy_training_data.py tests/test_laya_downstream.py -q
.venv/bin/python scripts/prepare_laya_privacy.py
LAYA_MODEL=$(.venv/bin/python -c 'import json; print(json.load(open(".cache/models.json"))["laya"])')
.venv/bin/python scripts/run_laya_privacy.py --dataset data/privacy_fixtures.jsonl --model-path "$LAYA_MODEL" --limit 1 --output reports/laya_privacy_base_smoke.json
.venv/bin/python scripts/train_laya_privacy.py --task tasks/medical_privacy.yaml --base-path "$LAYA_MODEL" --output checkpoints/laya_privacy_smoke --smoke
.venv/bin/python -m pytest -q -m 'not integration'
