#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=24:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME=/home2/anivarth/tah_proj/hospital-ai-model-gateway/.worktrees/laya-minimization/.cache/huggingface
export PYTHONPATH="$PWD" USE_TF=0 TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
LAYA_MODEL=$(.venv/bin/python -c 'import json; print(json.load(open(".cache/models.json"))["laya"])')
.venv/bin/python scripts/train_laya_privacy.py --task tasks/medical_privacy.yaml --base-path "$LAYA_MODEL" --output checkpoints/laya_privacy
.venv/bin/python scripts/run_laya_privacy.py --dataset data/privacy_fixtures.jsonl --model-path checkpoints/laya_privacy --output reports/laya_privacy_tuned_exact_full.json
.venv/bin/python scripts/run_laya_privacy.py --dataset data/summarization_pilot_llm_injected.jsonl --model-path checkpoints/laya_privacy --output reports/laya_privacy_tuned_injected_full.json
.venv/bin/python scripts/run_laya_downstream.py --mode privacy --dataset data/summarization_pilot_llm_injected.jsonl --base-report reports/laya_privacy_base_injected_full.json --tuned-report reports/laya_privacy_tuned_injected_full.json --max-new-tokens 256 --output reports/laya_privacy_downstream_injected_full.json
.venv/bin/python scripts/run_laya_downstream.py --mode privacy --dataset data/privacy_fixtures.jsonl --base-report reports/laya_privacy_base_exact_full.json --tuned-report reports/laya_privacy_tuned_exact_full.json --max-new-tokens 256 --output reports/laya_privacy_downstream_exact_full.json
.venv/bin/python scripts/compare_laya.py --base reports/laya_privacy_base_exact_full.json --tuned reports/laya_privacy_tuned_exact_full.json --output reports/laya_privacy_exact_comparison.json
.venv/bin/python scripts/compare_laya.py --base reports/laya_privacy_base_injected_full.json --tuned reports/laya_privacy_tuned_injected_full.json --output reports/laya_privacy_injected_comparison.json
