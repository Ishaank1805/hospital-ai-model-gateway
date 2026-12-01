#!/bin/bash
#SBATCH --job-name=eval_qa_300
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --gres=gpu:4
#SBATCH -c 40
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_downstream_qa_300_%j.out
#SBATCH --error=logs/eval_downstream_qa_300_%j.err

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

echo "Running 4-GPU downstream QA evaluation on all 300 test patients..."
python -u experiments/evaluate_downstream_qa_4gpu.py \
    --test_file data/selector_test.jsonl \
    --checkpoint checkpoints/task_selector \
    --out_dir reports \
    --laya_report reports/laya_downstream_qa_full.json

echo "=== Job Completed: $(date) ==="
