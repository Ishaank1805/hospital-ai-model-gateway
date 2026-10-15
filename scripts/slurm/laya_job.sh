#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=12:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.cache/huggingface"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false USE_TF=0
export TORCH_DISABLE_NATIVE_JIT=1
nvidia-smi
.venv/bin/python "$@"
