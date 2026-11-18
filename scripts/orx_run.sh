#!/usr/bin/env bash
# Fixed run command for this project: `bash scripts/orx_run.sh`. Each experiment branch sets its stage in experiment.env.
set -euo pipefail
cd "$(dirname "$0")/.."
source experiment.env
export LH_DATA="${LH_DATA:-$HOME/lh-disclosure-data/benchmark_v5.json}"
export LH_OUT="${LH_OUT:-$HOME/lh-disclosure-results}"
export DTYPE_LOCAL DTYPE_CLOUD
nvidia-smi -L || true
test -f "$LH_DATA" || { echo "missing LongHealth data at $LH_DATA" >&2; exit 2; }
for m in "$HOME/models/Qwen3.5-4B" /share1/vikeshkansal/models/Qwen3.5-9B; do
  test -f "$m/config.json" || { echo "missing model at $m" >&2; exit 2; }
done
exec "$HOME/envs/lh-disclosure/bin/python" scripts/draft_retrieval.py "$STAGE"
