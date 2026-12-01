#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
ready="/scratch/anivarth/models/.ready-${SLURM_JOB_ID:?}"
echo "Waiting for checkpoints on $(hostname)"
for ((attempt=0; attempt<180; attempt++)); do
    [[ -f "$ready" ]] && break
    sleep 10
done
test -f "$ready"
python="$HOME/tah/.venv-crossed/bin/python"
runtime="/scratch/anivarth/qwen-runtime-${SLURM_JOB_ID:?}"
mkdir -p "$runtime"
export TMPDIR="$runtime/tmp"
mkdir -p "$TMPDIR"
"$python" -c 'import torch; print("Using installed PyTorch", torch.__version__, flush=True)'
"$python" -m pip install --timeout 90 --retries 5 --no-cache-dir --target "$runtime" \
    'transformers==5.3.0' 'numpy==1.26.4'
"$python" -m pip install --timeout 90 --retries 5 --no-cache-dir --no-deps --target "$runtime" \
    'accelerate==1.13.0' 'psutil==7.2.2'
export PYTHONPATH="$runtime"
pids=()
for shard in 0 1 2 3; do
    "$python" -u chart_lora.py "$shard" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
test "$failed" -eq 0
"$python" -u chart_lora.py evaluate
