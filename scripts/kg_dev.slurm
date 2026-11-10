#!/bin/bash
#SBATCH --job-name=kg-dev
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode074
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/dev-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
export PATH="$HOME/.local/bin:$PATH"
uv pip install --python .venv/bin/python 'transformers==5.5.4'
uv pip freeze --python .venv/bin/python > logs/dev-packages-${SLURM_JOB_ID}.txt
run="$1"
hostname
for extractor in original qwen25 qwen35; do
  .venv/bin/python scripts/kg_eval.py extract --run "$run" --extractor "$extractor" --batch-size 4
  .venv/bin/python scripts/kg_eval.py features --run "$run" --extractor "$extractor" --artifacts artifacts
done
.venv/bin/python scripts/kg_eval.py contexts --run "$run"
.venv/bin/python scripts/kg_eval.py answer --run "$run" --batch-size 8
.venv/bin/python scripts/kg_eval.py report --run "$run"
.venv/bin/python scripts/kg_eval.py freeze --run "$run"
