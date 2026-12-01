#!/bin/bash
#SBATCH --job-name=kg-oracle-cui
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode070
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/oracle-cui-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
.venv/bin/python scripts/kg_medmentions.py evaluate --artifacts artifacts --run reports/kg/medmentions-oracle-v1
