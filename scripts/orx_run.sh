#!/usr/bin/env bash
# Fixed run command for this project: `bash scripts/orx_run.sh`. Each experiment branch sets its stage in experiment.env.
set -euo pipefail
cd "$(dirname "$0")/.."
source experiment.env
export LH_DATA="${LH_DATA:-$HOME/lh-disclosure-data/benchmark_v5.json}"
export LH_OUT="${LH_OUT:-$HOME/lh-disclosure-results}"
export DTYPE_LOCAL DTYPE_CLOUD
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L || true
test -f "$LH_DATA" || { echo "missing LongHealth data at $LH_DATA" >&2; exit 2; }
# /share1 exists only on the Ada login node: copy the 9B to this node's local /scratch (skipped if already there).
SHARED=/share1/vikeshkansal/models/Qwen3.5-9B
if [ ! -f "$SHARED/config.json" ]; then
  export CLOUD_MODEL="/scratch/$USER/models/Qwen3.5-9B"
  mkdir -p "$CLOUD_MODEL"
  df -h /scratch | tail -1
  rsync -a -e "ssh -i $HOME/.ssh/id_ed25519_mesh -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new" \
    "ada-gw1.iiit.ac.in:$SHARED/" "$CLOUD_MODEL/"
  echo "9B staged to $CLOUD_MODEL ($(du -sh "$CLOUD_MODEL" | cut -f1))"
fi
for m in "$HOME/models/Qwen3.5-4B" "${CLOUD_MODEL:-$SHARED}"; do
  test -f "$m/config.json" || { echo "missing model at $m" >&2; exit 2; }
done
exec "$HOME/envs/lh-disclosure/bin/python" scripts/draft_retrieval.py "$STAGE"
