#!/bin/bash
# Retrain the selector on 4 GPUs (docs/prereg_retrain_wide.md). Submit from the root of a clean checkout:
#
#   mkdir -p logs && VARIANT=narrow sbatch scripts/retrain_slurm.sh
#   mkdir -p logs && VARIANT=wide sbatch scripts/retrain_slurm.sh
#
# Writes the checkpoint to $CKPT_ROOT/task_selector_$VARIANT (outside the repository) and the lock file
# data/selector_checkpoint_$VARIANT.lock.json (inside it). Commit the lock file before any evaluation.
# Overrides: CKPT_ROOT (default $HOME/hospital-ai-model-gateway/checkpoints), BASE_MODEL (hub id or a
# local snapshot of microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract), CONDA_BASE, CONDA_ENV.
#SBATCH --job-name=retrain_selector
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --gres=gpu:4
#SBATCH -c 40
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/retrain-%j.out
#SBATCH --error=logs/retrain-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -z "${VARIANT:-}" ]; then echo "set VARIANT=narrow or VARIANT=wide" >&2; exit 1; fi
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/pyg}"
CKPT_ROOT="${CKPT_ROOT:-$HOME/hospital-ai-model-gateway/checkpoints}"
export HF_HOME="/ssd_scratch/${USER}/hf_cache"
export TRANSFORMERS_CACHE="/ssd_scratch/${USER}/hf_cache"
export TORCH_HOME="/ssd_scratch/${USER}/torch_cache"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CKPT_ROOT"
set +u
# shellcheck disable=SC1091
source "$CONDA_BASE/bin/activate" "$CONDA_ENV"
set -u
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "=== retrain $VARIANT, job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

args=(--variant "$VARIANT" --output-dir "$CKPT_ROOT/task_selector_$VARIANT")
if [ -n "${BASE_MODEL:-}" ]; then args+=(--base-model "$BASE_MODEL"); fi
python scripts/retrain_selector.py "${args[@]}"
echo "=== done at $(date)"
