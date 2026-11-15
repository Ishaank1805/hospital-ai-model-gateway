#!/bin/bash
# Run every stage of a LongHealth run on one GPU, one model at a time, then analyze.
# Resumable: run the same command again to continue after an interruption.
#
#   RUN_DIR=reports/longhealth/<run> PY=/home/ishaan/env/bin/python3 bash scripts/lh_workstation.sh
#
# Batch sizes per model (lower one after an out-of-memory error): BS_LOCAL (4), BS_7B (4), BS_14B (2), BS_32B (1).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_DIR="${RUN_DIR:?set RUN_DIR}"
PY="${PY:-python3}"
GPU="${GPU:-0}"
mkdir -p logs
EXPERTS=$("$PY" -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['identity']['experts']))" "$RUN_DIR/manifest.json")
bs() { case "$1" in *7b*) echo "${BS_7B:-4}";; *14b*) echo "${BS_14B:-2}";; *32b*) echo "${BS_32B:-1}";; *) echo "${BS_LOCAL:-4}";; esac; }
run() {
  echo "=== $(date -u +%FT%TZ) $*" | tee -a logs/lh-workstation.log
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/lh_run.py stage --run-dir "$RUN_DIR" "$@" 2>&1 | tee -a logs/lh-workstation.log
}
run --stage p0_local --batch-size "$(bs local)"
run --stage p3_rewrite --batch-size "$(bs local)"
for E in $EXPERTS; do
  for S in p1_full p2_cut p4_plan; do run --stage "$S" --expert "$E" --batch-size "$(bs "$E")"; done
done
for E in $EXPERTS; do run --stage p4_execute --expert "$E" --batch-size "$(bs local)"; done
for E in $EXPERTS; do
  for S in p3_answer p4_aggregate; do run --stage "$S" --expert "$E" --batch-size "$(bs "$E")"; done
done
"$PY" scripts/lh_run.py analyze --run-dir "$RUN_DIR" 2>&1 | tee -a logs/lh-workstation.log
echo "=== $(date -u +%FT%TZ) all stages done" | tee -a logs/lh-workstation.log
