#!/bin/bash
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --gres=gpu:4
#SBATCH -c 40
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH -o logs/neural_4gpu_%j.out
#SBATCH -e logs/neural_4gpu_%j.err

# Fast local NVMe SSD storage for large model weights and HF cache
if [ -d "/ssd_scratch" ]; then
    export HF_HOME="/ssd_scratch/${USER}/hf_cache"
    export TRANSFORMERS_CACHE="/ssd_scratch/${USER}/hf_cache"
    export TORCH_HOME="/ssd_scratch/${USER}/torch_cache"
    mkdir -p "$HF_HOME" "$TORCH_HOME"
fi

mkdir -p logs reports
source ~/miniconda3/bin/activate pyg
cd ~/hospital-ai-model-gateway

echo "=== Running 4-GPU Neural LLM Evaluation on Ada ==="
echo "Node: $(hostname)"
echo "HF_HOME: $HF_HOME"
nvidia-smi

python -u experiments/evaluate_neural_llm_4gpu.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --data_file data/summarization_pilot_llm_injected.jsonl \
    --samples 100 \
    --tokens 256

echo "=== Job Completed ==="
