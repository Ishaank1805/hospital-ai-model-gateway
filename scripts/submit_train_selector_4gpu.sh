#!/bin/bash
#SBATCH --job-name=train_selector_4gpu
#SBATCH -A research
#SBATCH -p u22
#SBATCH -q medium
#SBATCH --gres=gpu:4
#SBATCH -c 40
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_selector_4gpu_%j.out
#SBATCH --error=logs/train_selector_4gpu_%j.err

echo "=== Job Started: $(date) ==="
echo "Node: $(hostname)"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"

# Crucial Cluster Storage Configuration
export USER=$(whoami)
export HF_HOME="/ssd_scratch/${USER}/hf_cache"
export TRANSFORMERS_CACHE="/ssd_scratch/${USER}/hf_cache"
export TORCH_HOME="/ssd_scratch/${USER}/torch_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$TORCH_HOME" logs checkpoints

source /home2/ishaan.karan/miniconda3/bin/activate /home2/ishaan.karan/miniconda3/envs/pyg

cd /home2/ishaan.karan/hospital-ai-model-gateway

# Step 1: Ensure dataset has full scaled examples
TRAIN_COUNT=$(wc -l < data/selector_train.jsonl 2>/dev/null || echo 0)
if [ "$TRAIN_COUNT" -lt 1000 ]; then
    echo "Preparing scaled selector training dataset from Asclepius (3,000 train, 300 val, 300 test)..."
    python experiments/prepare_selector_dataset.py --train 3000 --val 300 --test 300
fi

# Step 2: Launch 4-GPU Training (5 epochs)
echo "Starting multi-GPU training of PubMedBERT Selector (5 epochs)..."
python experiments/train_selector.py \
    --train_file data/selector_train.jsonl \
    --val_file data/selector_val.jsonl \
    --output_dir checkpoints/task_selector \
    --model_name microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract \
    --epochs 5 \
    --batch_size 16 \
    --lr 3e-5 \
    --pos_weight 2.5

# Step 3: Run held-out evaluation benchmark
echo "Evaluating trained selector on held-out test set..."
python experiments/evaluate_selector_spans.py \
    --test_file data/selector_test.jsonl \
    --checkpoint checkpoints/task_selector

# Step 4: Run downstream clinical task QA benchmark
echo "Running downstream clinical task QA evaluation benchmark..."
python experiments/evaluate_downstream_qa.py \
    --test_file data/selector_test.jsonl \
    --checkpoint checkpoints/task_selector \
    --samples 30

echo "=== Job Completed: $(date) ==="
