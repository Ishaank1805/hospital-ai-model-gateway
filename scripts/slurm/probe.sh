#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=00:10:00
set -euo pipefail
nvidia-smi
/home2/anivarth/CausalRepLearning/.venv/bin/python - <<'PY'
import sys, importlib.util
print(sys.version)
import torch
print('torch',torch.__version__,'cuda',torch.cuda.is_available())
for name in ['transformers','pytest','pip','huggingface_hub']:
 print(name,importlib.util.find_spec(name))
PY
