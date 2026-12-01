#!/bin/bash
#SBATCH --job-name=train_sel_hybrid
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --gres=gpu:4
#SBATCH -c 40
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_selector_hybrid_%j.out
#SBATCH --error=logs/train_selector_hybrid_%j.err

echo "=== Hybrid Selector Retraining Job Started: $(date) ==="
echo "Node: $(hostname)"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"

# Cluster Storage Configuration
export USER=$(whoami)
export HF_HOME="/ssd_scratch/${USER}/hf_cache"
export TRANSFORMERS_CACHE="/ssd_scratch/${USER}/hf_cache"
export TORCH_HOME="/ssd_scratch/${USER}/torch_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$TORCH_HOME" logs checkpoints/task_selector_hybrid reports/eval_hybrid

source /home2/ishaan.karan/miniconda3/bin/activate /home2/ishaan.karan/miniconda3/envs/pyg

cd /home2/ishaan.karan/hospital-ai-model-gateway

# Step 1: Launch Multi-GPU Training on Hybrid Verified Supervision
echo "Starting multi-GPU training of Hybrid-Supervised PubMedBERT Selector (5 epochs)..."
python experiments/train_selector.py \
    --train_file data/selector_train_hybrid.jsonl \
    --val_file data/selector_val_hybrid.jsonl \
    --output_dir checkpoints/task_selector_hybrid \
    --model_name microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract \
    --epochs 5 \
    --batch_size 16 \
    --lr 3e-5 \
    --pos_weight 2.5

# Step 2: Evaluate Retrained Selector on Held-Out Gold Curated Test Benchmark
echo "Evaluating retrained hybrid selector on gold curated test set..."
python experiments/evaluate_selector_spans.py \
    --test_file data/selector_gold_curated_test.jsonl \
    --checkpoint checkpoints/task_selector_hybrid \
    --out_dir reports/eval_hybrid

# Step 3: Run Downstream Clinical Task QA Benchmark
echo "Running downstream QA evaluation with hybrid selector..."
python experiments/evaluate_downstream_qa.py \
    --test_file data/selector_gold_curated_test.jsonl \
    --checkpoint checkpoints/task_selector_hybrid \
    --samples 30

echo "=== Hybrid Selector Retraining Completed: $(date) ==="
