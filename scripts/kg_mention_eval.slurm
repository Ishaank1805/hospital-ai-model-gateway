#!/bin/bash
#SBATCH --job-name=kg-mention-eval
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode070
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/mention-eval-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
hostname
run="$1"
role="${2:-development}"
case "$role" in development|confirmation) ;; *) exit 1;; esac
.venv/bin/python scripts/kg_mention_eval.py encode --run "$run" --role "$role" --artifacts artifacts
.venv/bin/python scripts/kg_mention_eval.py contexts --run "$run" --role "$role"
if test "$role" = development && test -n "${3:-}"; then
  .venv/bin/python scripts/kg_mention_eval.py reuse --run "$run" --role development --source-run "$3"
fi
.venv/bin/python scripts/kg_mention_eval.py answer --run "$run" --role "$role"
.venv/bin/python scripts/kg_mention_eval.py report --run "$run" --role "$role"
if test "$role" = development; then
  .venv/bin/python scripts/kg_mention_eval.py freeze --run "$run"
fi
