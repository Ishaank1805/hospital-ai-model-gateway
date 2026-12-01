#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_XET=1
export PIP_CACHE_DIR="$PWD/.cache/pip"
/usr/local/apps/python-3.12.4/bin/python3.12 -m venv .venv
# Reuse installed CUDA tensor libraries read-only; all new packages stay in this worktree.
printf '%s\n' /home2/anivarth/CausalRepLearning/.venv/lib/python3.12/site-packages > .venv/lib/python3.12/site-packages/existing_cuda.pth
.venv/bin/python -m pip install 'laya==0.3.21' 'transformers>=5,<6' 'pytest>=8' pyyaml 'pydantic>=2.7' ollama rouge-score
mkdir -p third_party
if [ ! -d third_party/Laya-Finetune ]; then
 git clone https://github.com/zamax14/Laya-Finetune.git third_party/Laya-Finetune
fi
git -C third_party/Laya-Finetune checkout 398db7fb6e793fe9fbefd08afe89bc2e328eda77
.venv/bin/python -m pip install --no-deps -e third_party/Laya-Finetune
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pip freeze > .cache/environment.txt
.venv/bin/python scripts/download_models.py
.venv/bin/python -m pytest tests/test_laya_execution.py -q
