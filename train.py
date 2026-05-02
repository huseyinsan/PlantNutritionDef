"""
train.py - Training and evaluation entry-point.

Usage: python train.py
"""

import copy
import os
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import get_dataloaders
from model import build_model

torch.manual_seed(config.SEED)
np.random.seed(config.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.SEED)


def train(model, dataloaders, class_names):
    device = config.DEVICE
    model = model.to(device)
    print(f"[INFO] Device: {device}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE, min_lr=config.LR_SCHEDULER_MIN_LR,
    )
    scaler = torch.amp.GradScaler(enabled=config.USE_AMP)

    best_weights = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    patience_ctr = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    start = time.time()
    for epoch in range(1, config.EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.EPOCHS}")
        print("-" * 40)

        for phase in ("train", "val"):
            if phase not in dataloaders:
                continue
            is_train = phase == "train"
            model.train() if is_train else model.eval()

            run_loss, run_correct, total = 0.0, 0, 0
            pbar = tqdm(dataloaders[phase], desc=f"  {phase}", leave=False)

            for inputs, labels in pbar:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                bs = inputs.size(0)
                optimizer.zero_grad(set_to_none=True)

                with torch.set_grad_enabled(is_train):
                    with torch.amp.autocast(device_type=device.type, enabled=config.USE_AMP):
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                    if is_train:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()

                run_loss += loss.item() * bs
                run_correct += (outputs.argmax(1) == labels).sum().item()
                total += bs

            ep_loss = run_loss / total
            ep_acc = run_correct / total
            history[f"{phase}_loss"].append(ep_loss)
            history[f"{phase}_acc"].append(ep_acc)
            print(f"  {phase}  Loss: {ep_loss:.4f}  Acc: {ep_acc:.4f}")

            if phase == "val":
                scheduler.step(ep_loss)
                if ep_loss < best_val_loss:
                    best_val_loss = ep_loss
                    best_weights = copy.deepcopy(model.state_dict())
                    torch.save({"model_state_dict": model.state_dict(), "class_names": class_names}, config.BEST_MODEL_PATH)
                    patience_ctr = 0
                    print(f"  -> Saved best model to {config.BEST_MODEL_PATH}")
                else:
                    patience_ctr += 1

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if patience_ctr >= config.EARLY_STOPPING_PATIENCE:
            print(f"\n[STOP] Early stopping (patience={config.EARLY_STOPPING_PATIENCE})")
            break

    elapsed = time.time() - start
    print(f"\nDone in {elapsed // 60:.0f}m {elapsed % 60:.0f}s | Best val loss: {best_val_loss:.4f}")
    model.load_state_dict(best_weights)
    return history


def evaluate(model, dataloader, class_names):
    device = config.DEVICE
    model = model.to(device).eval()
    preds_all, labels_all = [], []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="  Eval", leave=False):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=config.USE_AMP):
                out = model(inputs)
            preds_all.extend(out.argmax(1).cpu().numpy())
            labels_all.extend(labels.cpu().numpy())

    print("\n--- Classification Report ---")
    print(classification_report(labels_all, preds_all, target_names=class_names))

    cm = confusion_matrix(labels_all, preds_all)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) - 1)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion Matrix")
    fig.tight_layout()
    path = os.path.join(config.PROJECT_ROOT, "confusion_matrix.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"[INFO] Confusion matrix -> {path}")


def plot_history(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    a1.plot(epochs, history["train_loss"], label="Train")
    if history["val_loss"]: a1.plot(epochs, history["val_loss"], label="Val")
    a1.set_title("Loss"); a1.set_xlabel("Epoch"); a1.legend()
    a2.plot(epochs, history["train_acc"], label="Train")
    if history["val_acc"]: a2.plot(epochs, history["val_acc"], label="Val")
    a2.set_title("Accuracy"); a2.set_xlabel("Epoch"); a2.legend()
    fig.tight_layout()
    p = os.path.join(config.PROJECT_ROOT, "training_curves.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"[INFO] Training curves -> {p}")


def main():
    print("Loading data...")
    dataloaders, class_names = get_dataloaders()

    print("Building model...")
    net = build_model(len(class_names))
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"  Total: {total:,} | Trainable: {trainable:,}")

    print("Training...")
    history = train(net, dataloaders, class_names)
    plot_history(history)

    eval_split = "test" if "test" in dataloaders else "val"
    if eval_split in dataloaders:
        print(f"\nEvaluating on '{eval_split}'...")
        evaluate(net, dataloaders[eval_split], class_names)

    print("\nDone.")


if __name__ == "__main__":
    main()