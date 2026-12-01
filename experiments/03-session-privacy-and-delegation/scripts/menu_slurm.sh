#!/bin/bash
# The disclosure-menu study on the cluster (docs/prereg_menu.md). Submit from the root of a clean checkout.
#
#   mkdir -p logs && STAGE=score sbatch scripts/menu_slurm.sh                       # once; prints RUN_DIR
#   STAGE=answer RUN_DIR=reports/menu/<run> READER=qwen2.5-7b sbatch scripts/menu_slurm.sh
#   (one answer job per reader; re-submit the same command to resume a reader that timed out)
#   STAGE=recheck RUN_DIR=reports/menu/<run> READER=qwen2.5-14b sbatch scripts/menu_slurm.sh
#   (re-answers 200 sampled contexts and compares with the stored answers; AWQ_LOADER=autoawq for the 32B option)
#
# The Step 3 reference, gpt-oss-120b on Groq, needs no GPU: run it on the login node with GROQ_API_KEY set
# (it stops cleanly at the daily cap; the same command resumes):
#   python scripts/menu_run.py answer --run-dir <run> --reader gpt-oss-120b --tokenizer-path <Qwen2.5-3B snapshot>
# analyze, menu and validate need no GPU: run them on the login node:
#   python scripts/menu_run.py analyze --run-dir <run>; ... menu --run-dir <run>; ... validate --run-dir <run>
#
# Overrides: SELECTOR (original or wide), SELECTOR_CKPT, CKPT_ROOT, READER_PATH (Qwen2.5-3B snapshot, for
# counting tokens), ENGINE (hf or vllm; fixed at score time), BATCH_SIZE, SHARDS (default: GPUs allocated),
# LIMIT (smoke test), CONDA_BASE, CONDA_ENV. Llama readers need HF_TOKEN with Meta's licence accepted.
# The 14B and 32B readers need a GPU with at least 32 GB: submit those with -p <that partition>.
#SBATCH --job-name=menu
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/menu-%j.out
#SBATCH --error=logs/menu-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
STAGE="${STAGE:?set STAGE=score or STAGE=answer}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/pyg}"
SELECTOR="${SELECTOR:-original}"
CKPT_ROOT="${CKPT_ROOT:-$HOME/hospital-ai-model-gateway/checkpoints}"
if [ "$SELECTOR" = original ]; then default_ckpt="$CKPT_ROOT/task_selector"; else default_ckpt="$CKPT_ROOT/task_selector_$SELECTOR"; fi
SELECTOR_CKPT="${SELECTOR_CKPT:-$default_ckpt}"
READER_PATH="${READER_PATH:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1}"
export HF_HOME="/ssd_scratch/${USER}/hf_cache"
export TRANSFORMERS_CACHE="/ssd_scratch/${USER}/hf_cache"
mkdir -p "$HF_HOME" logs
set +u
# shellcheck disable=SC1091
source "$CONDA_BASE/bin/activate" "$CONDA_ENV"
set -u
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "=== menu $STAGE, job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [ "$STAGE" = score ]; then
  args=(--selector "$SELECTOR" --selector-checkpoint "$SELECTOR_CKPT" --engine "${ENGINE:-hf}")
  if [ -d "$READER_PATH" ]; then args+=(--reader-path "$READER_PATH"); fi
  if [ -n "${LIMIT:-}" ]; then args+=(--limit "$LIMIT"); fi
  python scripts/menu_run.py score "${args[@]}"
elif [ "$STAGE" = answer ]; then
  RUN_DIR="${RUN_DIR:?set RUN_DIR}"; READER="${READER:?set READER}"
  gpus=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU" || true)
  if [ "${gpus:-0}" -lt 1 ]; then gpus=1; fi
  SHARDS="${SHARDS:-$gpus}"
  pids=()
  for k in $(seq 0 $((SHARDS - 1))); do
    CUDA_VISIBLE_DEVICES=$((k % gpus)) python scripts/menu_run.py answer --run-dir "$RUN_DIR" --reader "$READER" \
      --shard "$k/$SHARDS" --batch-size "${BATCH_SIZE:-16}" > "logs/menu-answer-$READER-$k-${SLURM_JOB_ID:-local}.log" 2>&1 &
    pids+=($!)
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  if [ "$failed" -ne 0 ]; then echo "a shard failed or timed out; re-submit the same command to resume" >&2; exit 1; fi
elif [ "$STAGE" = recheck ]; then
  RUN_DIR="${RUN_DIR:?set RUN_DIR}"; READER="${READER:?set READER}"
  python scripts/menu_run.py recheck --run-dir "$RUN_DIR" --reader "$READER" --awq-loader "${AWQ_LOADER:-transformers}" \
    --batch-size "${BATCH_SIZE:-16}"
else
  echo "STAGE must be score, answer or recheck here; run analyze, menu, validate and recheck-summary on the login node" >&2
  exit 1
fi
echo "=== done at $(date)"
