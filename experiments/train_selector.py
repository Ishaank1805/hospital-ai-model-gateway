"""
Training Pipeline for Task-Conditioned Clinical Text Selector.
Trains a pretrained clinical encoder (e.g., PubMedBERT) across GPUs on Ada cluster
to predict task-conditioned evidence tokens with class-weighted cross-entropy.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.selector.dataset import TaskConditionedClinicalDataset
from src.selector.model import TaskConditionedTextSelector

def compute_metrics(logits: torch.Tensor, labels: torch.Tensor):
    """
    Computes token-level precision, recall, and F1 on active note tokens (labels != -100).
    """
    preds = torch.argmax(logits, dim=-1)
    mask = (labels != -100)

    active_preds = preds[mask]
    active_labels = labels[mask]

    tp = ((active_preds == 1) & (active_labels == 1)).sum().item()
    fp = ((active_preds == 1) & (active_labels == 0)).sum().item()
    fn = ((active_preds == 0) & (active_labels == 1)).sum().item()

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn
    }

def train(
    train_file: str,
    val_file: str,
    output_dir: str = "checkpoints/task_selector",
    model_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 3e-5,
    pos_weight: float = 2.5
):
    print("=" * 70)
    print("TRAINING TASK-CONDITIONED CLINICAL EVIDENCE SELECTOR")
    print(f"Model Backbone: {model_name}")
    print(f"Train Dataset:  {train_file}")
    print(f"Val Dataset:    {val_file}")
    print(f"Output Checkpoint: {output_dir}")
    print("=" * 70)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_gpus = torch.cuda.device_count()
    print(f"Available CUDA GPUs: {num_gpus}")

    if torch.cuda.is_available():
        torch.set_num_threads(10)

    selector = TaskConditionedTextSelector(
        model_name=model_name,
        pos_weight=pos_weight,
        device=str(device)
    )

    if num_gpus > 1:
        print(f"Wrapping model with nn.DataParallel across {num_gpus} GPUs...")
        model = nn.DataParallel(selector)
    else:
        model = selector

    tokenizer = selector.tokenizer

    print("\nLoading datasets...")
    train_dataset = TaskConditionedClinicalDataset(train_file, tokenizer=tokenizer, max_length=512)
    val_dataset = TaskConditionedClinicalDataset(val_file, tokenizer=tokenizer, max_length=512)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    print(f"Train samples: {len(train_dataset)} ({len(train_loader)} batches)")
    print(f"Val samples:   {len(val_dataset)} ({len(val_loader)} batches)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)

    best_val_f1 = 0.0
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            optimizer.zero_grad()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                token_type_ids=token_type_ids
            )
            loss = outputs["loss"].mean() if num_gpus > 1 else outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

            if (step + 1) % 50 == 0 or (step + 1) == len(train_loader):
                elapsed = time.time() - t0
                print(f"Epoch [{epoch}/{epochs}] Step [{step+1}/{len(train_loader)}] Loss: {loss.item():.4f} ({elapsed:.1f}s)")

        avg_train_loss = total_loss / max(len(train_loader), 1)

        # Validation Loop
        model.eval()
        val_loss = 0.0
        all_logits = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                token_type_ids = batch.get("token_type_ids")
                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    token_type_ids=token_type_ids
                )
                loss = outputs["loss"].mean() if num_gpus > 1 else outputs["loss"]
                val_loss += loss.item()
                all_logits.append(outputs["logits"].cpu())
                all_labels.append(labels.cpu())

        avg_val_loss = val_loss / max(len(val_loader), 1)
        cat_logits = torch.cat(all_logits, dim=0)
        cat_labels = torch.cat(all_labels, dim=0)
        metrics = compute_metrics(cat_logits, cat_labels)

        print("\n" + "-" * 60)
        print(f"EPOCH {epoch} EVALUATION:")
        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"Token Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f}")
        print("-" * 60 + "\n")

        # Save Best Checkpoint
        if metrics["f1"] > best_val_f1:
            best_val_f1 = metrics["f1"]
            print(f"--> New best validation F1 ({best_val_f1:.4f})! Saving checkpoint to {output_dir}...")
            save_target = selector.encoder if num_gpus <= 1 else model.module.encoder
            save_target.save_pretrained(out_path)
            tokenizer.save_pretrained(out_path)

            with open(out_path / "eval_metrics.json", "w") as f:
                json.dump({
                    "best_epoch": epoch,
                    "val_loss": avg_val_loss,
                    "val_f1": best_val_f1,
                    "val_precision": metrics["precision"],
                    "val_recall": metrics["recall"]
                }, f, indent=2)

    print(f"\nTraining complete! Best Validation F1: {best_val_f1:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, default="data/selector_train.jsonl")
    parser.add_argument("--val_file", type=str, default="data/selector_val.jsonl")
    parser.add_argument("--output_dir", type=str, default="checkpoints/task_selector")
    parser.add_argument("--model_name", type=str, default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--pos_weight", type=float, default=2.5)
    args = parser.parse_args()

    train(
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pos_weight=args.pos_weight
    )
