#!/bin/bash
#SBATCH --job-name=kg-mention-final
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=low
#SBATCH --nodelist=gnode070
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/mention-final-%j.log
set -euo pipefail
cd "$HOME/kg-emr-selection"
source scripts/kg_require_2080.sh
export HF_HOME="$HOME/kg-emr-selection/hf-cache"
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
run="$1"
test -f "$run/frozen.json"
.venv/bin/python scripts/kg_mention_audit.py --run "$run" --role development
.venv/bin/python scripts/kg_mention_cli_smoke.py "$run" .venv-mentions/bin/python
.venv-mentions/bin/python --version
.venv-mentions/bin/python scripts/kg_mention_eval.py cpu --run "$run" --role confirmation --artifacts artifacts
.venv/bin/python scripts/kg_mention_eval.py encode --run "$run" --role confirmation --artifacts artifacts
.venv/bin/python scripts/kg_mention_eval.py contexts --run "$run" --role confirmation
.venv/bin/python scripts/kg_mention_eval.py answer --run "$run" --role confirmation
.venv/bin/python scripts/kg_mention_eval.py report --run "$run" --role confirmation
.venv/bin/python scripts/kg_mention_audit.py --run "$run" --role confirmation
