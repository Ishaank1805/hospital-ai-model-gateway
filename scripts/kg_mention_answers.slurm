#!/bin/bash
#SBATCH --job-name=kg-mention-qa
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode070
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/mention-qa-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
.venv/bin/python scripts/kg_mention_eval.py answer --run "$1" --role development
.venv/bin/python scripts/kg_mention_eval.py report --run "$1" --role development
.venv/bin/python scripts/kg_mention_eval.py freeze --run "$1" --role development
