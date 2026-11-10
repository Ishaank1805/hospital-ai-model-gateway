#!/bin/bash
#SBATCH --job-name=kg-mentions
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode020
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/mentions-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
hostname
nvidia-smi --query-gpu=name,driver_version --format=csv
# Only these older GPU families are permitted for this probe, before loading CUDA.
gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
if printf '%s\n' "$gpu_names" | grep -Ev 'Tesla P100|Tesla V100|GTX 1080|RTX 2080|RTX 30[0-9]0|A100|A40|A6000'; then
  echo "GPU outside the probe allowlist" >&2
  exit 1
fi
.venv/bin/python scripts/kg_mentions.py link --input "$1/extracted.jsonl" --artifacts artifacts --output "$1/linked.jsonl"
