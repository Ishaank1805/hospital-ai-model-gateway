#!/bin/bash
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --gres=gpu:4
#SBATCH -c 40
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH -o logs/llm_inject_4gpu_%j.out
#SBATCH -e logs/llm_inject_4gpu_%j.err

if [ -d "/ssd_scratch" ]; then
    export HF_HOME="/ssd_scratch/${USER}/hf_cache"
    export TRANSFORMERS_CACHE="/ssd_scratch/${USER}/hf_cache"
    export TORCH_HOME="/ssd_scratch/${USER}/torch_cache"
    mkdir -p "$HF_HOME" "$TORCH_HOME"
fi

mkdir -p logs reports data
source ~/miniconda3/bin/activate pyg
cd ~/hospital-ai-model-gateway

echo "=== Running 4-GPU LLM Synthetic PHI Synthesis ==="
echo "Node: $(hostname)"
nvidia-smi

python -u experiments/llm_phi_injector_4gpu.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --samples 100

echo "=== LLM Synthesis Completed ==="
