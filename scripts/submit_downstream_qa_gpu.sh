#!/bin/bash
#SBATCH --job-name=eval_downstream_qa
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --gres=gpu:1
#SBATCH -c 10
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/eval_downstream_qa_%j.out
#SBATCH --error=logs/eval_downstream_qa_%j.err

echo "=== Job Started: $(date) ==="
echo "Node: $(hostname)"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"

export USER=$(whoami)
export HF_HOME="/ssd_scratch/${USER}/hf_cache"
export TRANSFORMERS_CACHE="/ssd_scratch/${USER}/hf_cache"
export TORCH_HOME="/ssd_scratch/${USER}/torch_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$TORCH_HOME" logs reports

source /home2/ishaan.karan/miniconda3/bin/activate /home2/ishaan.karan/miniconda3/envs/pyg
cd /home2/ishaan.karan/hospital-ai-model-gateway

echo "Re-evaluating selector spans on held-out test set with true document offsets..."
python experiments/evaluate_selector_spans.py \
    --test_file data/selector_test.jsonl \
    --checkpoint checkpoints/task_selector

echo "Running downstream clinical task QA benchmark (100 samples, 300 evaluations) on local GPU..."
python experiments/evaluate_downstream_qa.py \
    --test_file data/selector_test.jsonl \
    --checkpoint checkpoints/task_selector \
    --samples 100 \
    --engine local

echo "=== Job Completed: $(date) ==="
