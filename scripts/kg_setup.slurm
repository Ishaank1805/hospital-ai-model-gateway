#!/bin/bash
#SBATCH --job-name=kg-setup
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode074
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/setup-%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
uv venv --python 3.12 .venv
# The pinned CUDA Torch wheel and PyPI dependencies live on two official indexes.
uv pip sync --python .venv/bin/python --index https://download.pytorch.org/whl/cu126 \
  --index-strategy unsafe-best-match requirements-kg.lock
uv pip freeze --python .venv/bin/python > logs/packages.txt
.venv/bin/python -c 'import torch,transformers; print(torch.__version__, transformers.__version__); print(torch.cuda.get_device_name()); assert torch.cuda.is_available()'
