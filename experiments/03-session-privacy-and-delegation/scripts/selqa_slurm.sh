#!/bin/bash
# selqa300: PubMedBERT selector downstream QA on all 300 test patients, one GPU.
# Pre-registration: docs/prereg_selector_qa_300.md. Submit from the root of a clean checkout:
#
#   mkdir -p logs && sbatch scripts/selqa_slurm.sh                                  # full run
#   mkdir -p logs && LIMIT=5 sbatch scripts/selqa_slurm.sh                          # smoke test first
#   RESUME=reports/selqa300/<run_id> sbatch scripts/selqa_slurm.sh                  # after a timeout
#   TEST_SET=fresh sbatch scripts/selqa_slurm.sh       # fresh test set (docs/prereg_fresh_sets.md); resume runs
#                                                      # live under reports/selqa_fresh/ instead
#
# Overrides (defaults match the setup of the original run):
#   CONDA_BASE     $HOME/miniconda3
#   CONDA_ENV      $CONDA_BASE/envs/pyg
#   SELECTOR       original (default), wide or narrow; picks the default SELECTOR_CKPT
#   SKIP_LAYA      set to 1 to leave out the two Laya conditions (always left out on the fresh set)
#   SELECTOR_CKPT  $HOME/hospital-ai-model-gateway/checkpoints/task_selector
#   READER_PATH    the cached Qwen2.5-3B-Instruct snapshot at the pinned revision, if it exists
#SBATCH --job-name=selqa300
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/selqa300-%j.out
#SBATCH --error=logs/selqa300-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/pyg}"
SELECTOR="${SELECTOR:-original}"
CKPT_ROOT="${CKPT_ROOT:-$HOME/hospital-ai-model-gateway/checkpoints}"
if [ "$SELECTOR" = original ]; then default_ckpt="$CKPT_ROOT/task_selector"; else default_ckpt="$CKPT_ROOT/task_selector_$SELECTOR"; fi
SELECTOR_CKPT="${SELECTOR_CKPT:-$default_ckpt}"
READER_PATH="${READER_PATH:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1}"

set +u
# shellcheck disable=SC1091
source "$CONDA_BASE/bin/activate" "$CONDA_ENV"
set -u
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

echo "=== selqa300 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

args=(--selector "$SELECTOR" --selector-checkpoint "$SELECTOR_CKPT" --test-set "${TEST_SET:-original}")
if [ -d "$READER_PATH" ]; then
  args+=(--reader-path "$READER_PATH")
else
  echo "no snapshot at $READER_PATH; downloading Qwen2.5-3B-Instruct at the pinned revision"
fi
if [ -n "${RESUME:-}" ]; then args+=(--resume "$RESUME"); fi
if [ -n "${LIMIT:-}" ]; then args+=(--limit "$LIMIT"); fi
if [ -n "${SKIP_LAYA:-}" ]; then args+=(--skip-laya); fi

if python -c "import pytest" 2>/dev/null; then
  python -m pytest -q tests/test_selqa.py
else
  echo "pytest not installed in $CONDA_ENV; skipping unit tests"
fi

python scripts/selqa_run.py "${args[@]}"
echo "=== done at $(date)"
