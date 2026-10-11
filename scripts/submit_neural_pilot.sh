#!/bin/bash
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH -o logs/neural_pilot_%j.out
#SBATCH -e logs/neural_pilot_%j.err

mkdir -p logs reports
source ~/miniconda3/bin/activate pyg
cd ~/hospital-ai-model-gateway

echo "=== Running Neural LLM Pilot on Ada GPU ==="
echo "Node: $(hostname)"
nvidia-smi

python experiments/evaluate_neural_llm.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --samples 50 \
    --tokens 256

echo "=== Job Completed ==="
