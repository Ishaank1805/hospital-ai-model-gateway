#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.cache/huggingface" HF_HUB_DISABLE_XET=1
export PYTHONPATH="$PWD" USE_TF=0 PIP_CACHE_DIR="$PWD/.cache/pip"
/usr/local/apps/python-3.12.4/bin/python3.12 -m venv .venv
printf '%s\n' /home2/anivarth/tah_proj/hospital-ai-model-gateway/.worktrees/laya-minimization/.venv/lib/python3.12/site-packages /home2/anivarth/CausalRepLearning/.venv/lib/python3.12/site-packages > .venv/lib/python3.12/site-packages/retrieval_shared.pth
.venv/bin/python -m pip install -r requirements-retrieval.txt
.venv/bin/python -m pip freeze > reports/retrieval/environment.txt
.venv/bin/python scripts/prepare_retrieval.py
