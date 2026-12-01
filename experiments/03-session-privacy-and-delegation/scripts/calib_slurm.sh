#!/bin/bash
# Direction 3 on the cluster: score, a sharded sweep on every GPU of the node, then certify.
# Pre-registration: docs/prereg_calibrated_minimization.md. Submit from the root of a clean checkout:
#
#   mkdir -p logs && LIMIT=20 sbatch scripts/calib_slurm.sh                 # smoke test first
#   mkdir -p logs && sbatch scripts/calib_slurm.sh                          # full run
#   RUN_DIR=reports/calib/<run_id> sbatch scripts/calib_slurm.sh            # resume sweep + certify
#
#   TEST_SET=fresh sbatch scripts/calib_slurm.sh                           # fresh sets (docs/prereg_fresh_sets.md)
#
# Overrides: TEST_SET (original or fresh; default original), CALIBRATION (default for original:
# data/calibration_asclepius.jsonl; for fresh it comes from data/fresh_sets.lock.json), SHARDS (default: GPUs allocated),
# SELECTOR (original, wide or narrow), CKPT_ROOT, CONDA_BASE, CONDA_ENV, SELECTOR_CKPT, READER_PATH
# (as in scripts/selqa_slurm.sh).
#SBATCH --job-name=calib
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --gres=gpu:4
#SBATCH -c 40
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/calib-%j.out
#SBATCH --error=logs/calib-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/pyg}"
SELECTOR="${SELECTOR:-original}"
CKPT_ROOT="${CKPT_ROOT:-$HOME/hospital-ai-model-gateway/checkpoints}"
if [ "$SELECTOR" = original ]; then default_ckpt="$CKPT_ROOT/task_selector"; else default_ckpt="$CKPT_ROOT/task_selector_$SELECTOR"; fi
SELECTOR_CKPT="${SELECTOR_CKPT:-$default_ckpt}"
READER_PATH="${READER_PATH:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1}"
TEST_SET="${TEST_SET:-original}"
CALIBRATION="${CALIBRATION:-}"
if [ -z "$CALIBRATION" ] && [ "$TEST_SET" = original ]; then CALIBRATION=data/calibration_asclepius.jsonl; fi

export HF_HOME="/ssd_scratch/${USER}/hf_cache"
export TRANSFORMERS_CACHE="/ssd_scratch/${USER}/hf_cache"
export TORCH_HOME="/ssd_scratch/${USER}/torch_cache"
mkdir -p "$HF_HOME" "$TORCH_HOME"
export OMP_NUM_THREADS=10

set +u
# shellcheck disable=SC1091
source "$CONDA_BASE/bin/activate" "$CONDA_ENV"
set -u
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "=== calib job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"

reader_args=()
if [ -d "$READER_PATH" ]; then reader_args=(--reader-path "$READER_PATH"); fi

if python -c "import pytest" 2>/dev/null; then python -m pytest -q tests/test_calib.py; fi

if [ -z "${RUN_DIR:-}" ]; then
  score_args=(--test-set "$TEST_SET" --selector "$SELECTOR" --selector-checkpoint "$SELECTOR_CKPT")
  if [ -n "$CALIBRATION" ]; then score_args+=(--calibration "$CALIBRATION"); fi
  if [ -n "${LIMIT:-}" ]; then score_args+=(--limit "$LIMIT"); fi
  CUDA_VISIBLE_DEVICES=0 python scripts/calib_run.py score "${score_args[@]}" "${reader_args[@]}" | tee "logs/calib-score-${SLURM_JOB_ID:-local}.log"
  RUN_DIR=$(grep '^RUN_DIR=' "logs/calib-score-${SLURM_JOB_ID:-local}.log" | tail -1 | cut -d= -f2)
fi
echo "RUN_DIR=$RUN_DIR"

gpus=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU" || true)
if [ "${gpus:-0}" -lt 1 ]; then gpus=1; fi
SHARDS="${SHARDS:-$gpus}"
pids=()
for k in $(seq 0 $((SHARDS - 1))); do
  CUDA_VISIBLE_DEVICES=$((k % gpus)) python scripts/calib_run.py sweep --run-dir "$RUN_DIR" --shard "$k/$SHARDS" \
    "${reader_args[@]}" > "logs/calib-sweep-$k-${SLURM_JOB_ID:-local}.log" 2>&1 &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [ "$failed" -ne 0 ]; then
  echo "a sweep shard failed or timed out; resubmit with RUN_DIR=$RUN_DIR to resume" >&2
  exit 1
fi
python scripts/calib_run.py certify --run-dir "$RUN_DIR"
echo "=== done at $(date)"
