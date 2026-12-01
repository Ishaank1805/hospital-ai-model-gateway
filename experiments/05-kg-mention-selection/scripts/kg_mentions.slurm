#!/bin/bash
#SBATCH --job-name=kg-mentions
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode070
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/mentions-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
hostname
.venv/bin/python scripts/kg_mentions.py link --input "$1/extracted.jsonl" --artifacts artifacts --output "$1/linked.jsonl"
