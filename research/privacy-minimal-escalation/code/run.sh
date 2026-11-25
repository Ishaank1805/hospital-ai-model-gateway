#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python="$HOME/tah/.venv-crossed/bin/python"
runtime="/scratch/$USER/r27-runtime-${SLURM_JOB_ID:?}"
mkdir -p "$runtime" && export TMPDIR="$runtime/tmp" && mkdir -p "$TMPDIR"
# move the attacker model from home to node-local scratch before use
src=$(ls -d "$HOME"/tah/hf/hub/models--microsoft--MediPhi-Instruct/snapshots/*/ | head -1)
dst="/scratch/$USER/models/MediPhi-Instruct"
mkdir -p "$dst" && rsync -aL "$src" "$dst/" && du -sh "$dst"
"$python" -m pip install --timeout 90 --retries 5 --no-cache-dir --target "$runtime" 'transformers==5.3.0' 'numpy==1.26.4'
"$python" -m pip install --timeout 90 --retries 5 --no-cache-dir --no-deps --target "$runtime" 'accelerate==1.13.0' 'psutil==7.2.2'
export PYTHONPATH="$runtime" LH_DATA="$HOME/tah/datasets/longhealth/benchmark_v5.json" ATTACKER_MODEL="$dst"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$HOME/tah/r27/r27-attack.jsonl" ] && cp -n "$HOME/tah/r27/r27-attack.jsonl" . && wc -l r27-attack.jsonl
"$python" -u r27.py
cp r27-attack.jsonl "$HOME/tah/r27/"
