#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH -c 2
#SBATCH --mem=6G
#SBATCH --time=04:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_XET=1
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
path=snapshot_download('Qwen/Qwen2.5-3B-Instruct',revision='aa8e72537993ba99e69dfaafa59ed015b17504d1',allow_patterns=['*.json','*.safetensors','merges.txt','vocab.json'])
print('Pinned QA weights:',path,flush=True)
PY
