#!/bin/bash
# Run every stage of a knowledge-dependence run on one GPU, smallest model first, then analyze.
# Resumable: run the same command again to continue after an interruption.
#
#   RUN_DIR=reports/knowledge_dependence/<run> PY=/home/ishaan/env/bin/python3 bash scripts/kd_workstation.sh
#
# Batch sizes (lower one after an out-of-memory error): BS_SHORT for closed-book and evidence-only prompts
# (8 up to 8.5B parameters, 4 above), BS_SCORE_8B (2) and BS_SCORE_LARGE (1) for scoring, which includes whole records.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_DIR="${RUN_DIR:?set RUN_DIR}"
PY="${PY:-python3}"
GPU="${GPU:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p logs
list() {
  "$PY" - "$RUN_DIR/manifest.json" "$1" <<'PYEOF'
import json, sys
sys.path.insert(0, "scripts")
import lhf_run as F
readers = json.load(open(sys.argv[1]))["identity"][sys.argv[2]]
print(" ".join(sorted(readers, key=F.params_b)))
PYEOF
}
size() { "$PY" -c "import sys; sys.path.insert(0,'scripts'); import lhf_run as F; print(F.params_b('$1'))"; }
bs_short() { local b; b=$(size "$1"); "$PY" -c "print(${BS_SHORT:-8} if $b <= 8.5 else max(1, ${BS_SHORT:-8} // 2))"; }
bs_score() { local b; b=$(size "$1"); "$PY" -c "print(${BS_SCORE_8B:-2} if $b <= 8.5 else ${BS_SCORE_LARGE:-1})"; }
run() {
  echo "=== $(date -u +%FT%TZ) $*" | tee -a logs/kd-workstation.log
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/kd_run.py "$@" --run-dir "$RUN_DIR" 2>&1 | tee -a logs/kd-workstation.log
}
for R in $(list readers); do run answer --reader "$R" --condition closed --batch-size "$(bs_short "$R")"; done
for R in $(list score_readers); do run answer --reader "$R" --condition evidence --batch-size "$(bs_short "$R")"; done
for R in $(list score_readers); do run score --reader "$R" --batch-size "$(bs_score "$R")"; done
"$PY" scripts/kd_run.py analyze --run-dir "$RUN_DIR" 2>&1 | tee -a logs/kd-workstation.log
echo "=== $(date -u +%FT%TZ) all stages done" | tee -a logs/kd-workstation.log
