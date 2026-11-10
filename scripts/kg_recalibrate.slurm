#!/bin/bash
#SBATCH --job-name=kg-calibrate
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode074
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/calibrate-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
run="$1"
.venv/bin/python scripts/kg_eval.py contexts --run "$run"
.venv/bin/python scripts/kg_eval.py answer --run "$run" --batch-size 8
.venv/bin/python scripts/kg_eval.py report --run "$run"
.venv/bin/python scripts/kg_eval.py freeze --run "$run"
