#!/bin/bash
# Run every reader of a LongHealth confirmation run on one GPU, smallest first, then analyze.
# Resumable: run the same command again to continue after an interruption.
#
#   RUN_DIR=reports/longhealth_frontier/<run> PY=/home/ishaan/env/bin/python3 bash scripts/lhf_workstation.sh
#
# Batch sizes by size (lower one after an out-of-memory error): BS_SMALL (<=1.5B, 8), BS_3B (4), BS_8B (2), BS_LARGE (1).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_DIR="${RUN_DIR:?set RUN_DIR}"
PY="${PY:-python3}"
GPU="${GPU:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p logs
READERS=$("$PY" - "$RUN_DIR/manifest.json" <<'PYEOF'
import json, sys
sys.path.insert(0, "scripts")
import lhf_run as F
readers = json.load(open(sys.argv[1]))["identity"]["readers"]
print(" ".join(sorted(readers, key=F.params_b)))
PYEOF
)
bs() {
  local b; b=$("$PY" -c "import sys; sys.path.insert(0,'scripts'); import lhf_run as F; print(F.params_b('$1'))")
  "$PY" -c "b=$b; print(${BS_SMALL:-8} if b<=1.5 else ${BS_3B:-4} if b<=4.5 else ${BS_8B:-2} if b<=8.5 else ${BS_LARGE:-1})"
}
for R in $READERS; do
  echo "=== $(date -u +%FT%TZ) answer $R" | tee -a logs/lhf-workstation.log
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/lhf_run.py answer --run-dir "$RUN_DIR" --reader "$R" --batch-size "$(bs "$R")" 2>&1 | tee -a logs/lhf-workstation.log
done
"$PY" scripts/lhf_run.py analyze --run-dir "$RUN_DIR" 2>&1 | tee -a logs/lhf-workstation.log
echo "=== $(date -u +%FT%TZ) all readers done" | tee -a logs/lhf-workstation.log
