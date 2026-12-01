#!/bin/bash
# Run every reader of a session-abstention run on one GPU, smallest first (answers, then the reproducibility
# reruns), then analyze. Batch size is fixed at 1 by the pre-registration. Resumable: run the same command again.
#
#   RUN_DIR=reports/session_abstention/<run> PY=/home/ishaan/env/bin/python3 bash scripts/sa_workstation.sh
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_DIR="${RUN_DIR:?set RUN_DIR}"
PY="${PY:-python3}"
GPU="${GPU:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p logs
for R in qwen2.5-3b qwen2.5-7b qwen2.5-32b-awq; do
  for S in answer repro; do
    echo "=== $(date -u +%FT%TZ) $S $R" | tee -a logs/sa-workstation.log
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/sa_run.py "$S" --run-dir "$RUN_DIR" --reader "$R" 2>&1 | tee -a logs/sa-workstation.log
  done
done
"$PY" scripts/sa_run.py analyze --run-dir "$RUN_DIR" 2>&1 | tee -a logs/sa-workstation.log
echo "=== $(date -u +%FT%TZ) all readers done" | tee -a logs/sa-workstation.log
