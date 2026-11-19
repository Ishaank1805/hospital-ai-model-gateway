#!/bin/bash
# Run every reader of a collateral-inference run on one GPU, smallest first, then analyze.
# Resumable: run the same command again to continue after an interruption.
#
#   RUN_DIR=reports/collateral_inference/<run> PY=/home/ishaan/env/bin/python3 bash scripts/ci_workstation.sh
#
# Batch sizes (lower one after an out-of-memory error): BS_SMALL (1.5B, 8), BS_7B (4), BS_32B (2).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_DIR="${RUN_DIR:?set RUN_DIR}"
PY="${PY:-python3}"
GPU="${GPU:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p logs
bs() { case "$1" in *32b*) echo "${BS_32B:-2}";; *7b*) echo "${BS_7B:-4}";; *) echo "${BS_SMALL:-8}";; esac; }
for R in qwen2.5-1.5b qwen2.5-7b qwen2.5-32b-awq; do
  echo "=== $(date -u +%FT%TZ) answer $R" | tee -a logs/ci-workstation.log
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/ci_run.py answer --run-dir "$RUN_DIR" --reader "$R" --batch-size "$(bs "$R")" 2>&1 | tee -a logs/ci-workstation.log
done
"$PY" scripts/ci_run.py analyze --run-dir "$RUN_DIR" 2>&1 | tee -a logs/ci-workstation.log
echo "=== $(date -u +%FT%TZ) all readers done" | tee -a logs/ci-workstation.log
