#!/bin/bash
# Run every stage of a delegation run on one GPU, one model at a time, then analyze.
# Resumable: run the same command again to continue after an interruption.
#
#   RUN_DIR=reports/delegation/<run> PY=/home/ishaan/env/bin/python3 bash scripts/deleg_workstation.sh
#
# Overrides: BATCH_SIZE (default 16; lower it after an out-of-memory error), GPU (default 0).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_DIR="${RUN_DIR:?set RUN_DIR}"
PY="${PY:-python3}"
BS="${BATCH_SIZE:-16}"
GPU="${GPU:-0}"
mkdir -p logs
REMOTES=$("$PY" -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['identity']['remotes']))" "$RUN_DIR/manifest.json")
run() {
  echo "=== $(date -u +%FT%TZ) $*" | tee -a logs/deleg-workstation.log
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/deleg_run.py stage --run-dir "$RUN_DIR" --batch-size "$BS" "$@" 2>&1 | tee -a logs/deleg-workstation.log
}
run --stage p0_local
run --stage p3_rewrite
for R in $REMOTES; do run --stage p4_plan --remote "$R"; done
for R in $REMOTES; do run --stage p4_execute --remote "$R"; done
for R in $REMOTES; do run --stage p3_answer --remote "$R"; run --stage p4_aggregate --remote "$R"; done
"$PY" scripts/deleg_run.py analyze --run-dir "$RUN_DIR" 2>&1 | tee -a logs/deleg-workstation.log
echo "=== $(date -u +%FT%TZ) all stages done" | tee -a logs/deleg-workstation.log
