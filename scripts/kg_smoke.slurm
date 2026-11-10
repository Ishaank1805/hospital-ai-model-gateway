#!/bin/bash
#SBATCH --job-name=kg-smoke
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode074
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/kg_smoke.py "$@"
