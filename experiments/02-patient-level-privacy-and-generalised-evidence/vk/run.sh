#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../disclosure_pilot"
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
export PYTHONPATH="$runtime"
cd ..
export CLOUD_MODEL=/scratch/anivarth/models/Qwen3.5-9B-c202236235762e1c871ad0ccb60c8ee5ba337b9a
export LH_DATA="$HOME/tah/datasets/longhealth/benchmark_v5.json" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DB=$(ls "$HOME"/tah/datasets/synthetic-hospital/*/benchmark_v1.3.db)
mkdir -p "$HOME/tah/r21"
"$python" -u vk/scripts/round21.py "$DB" "$HOME/tah/r21"
