"""
train.py — Training loop for CNN1D time-series classifier.

Features:
  - AdamW optimiser with cosine LR schedule + warmup
  - Early stopping on validation loss
  - Per-epoch metrics logged to train_log.csv
  - Best checkpoint saved to checkpoints/best.pt

Usage:
    python train.py
    python train.py --epochs 100 --batch 64 --lr 3e-3
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model.cnn1d import CNN1D
from data.generate import generate_dataset, train_val_test_split, CLASS_NAMES


def make_loaders(batch_size: int, seed: int):
    X, y = generate_dataset(n_per_class=300, seed=seed)
    splits = train_val_test_split(X, y, seed=seed)
    X_tr, y_tr, X_va, y_va, X_te, y_te = splits

    def to_loader(Xd, yd, shuffle):
        ds = TensorDataset(torch.from_numpy(Xd), torch.from_numpy(yd))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)

    return (to_loader(X_tr, y_tr, True),
            to_loader(X_va, y_va, False),
            (torch.from_numpy(X_te), torch.from_numpy(y_te)))


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, (X_te, y_te) = make_loaders(args.batch, args.seed)

    model = CNN1D(n_channels=6, n_classes=len(CLASS_NAMES), dropout=args.dropout)
    model.to(device)
    print(f"Parameters: {model.n_params:,}")

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    # Cosine LR with linear warmup
    def lr_lambda(step):
        warmup = args.epochs // 10
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, args.epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda)

    Path("checkpoints").mkdir(exist_ok=True)
    log_rows  = []
    best_val  = float("inf")
    patience  = args.patience
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        # ── Train ──────────────────────────────────────────────────────────────
        model.train()
        tr_loss, tr_correct, n_tr = 0.0, 0, 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimiser.zero_grad()
            logits = model(Xb)
            loss   = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            tr_loss    += loss.item() * len(yb)
            tr_correct += (logits.argmax(1) == yb).sum().item()
            n_tr       += len(yb)
        scheduler.step()

        # ── Validate ───────────────────────────────────────────────────────────
        model.eval()
        va_loss, va_correct, n_va = 0.0, 0, 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                logits = model(Xb)
                loss   = criterion(logits, yb)
                va_loss    += loss.item() * len(yb)
                va_correct += (logits.argmax(1) == yb).sum().item()
                n_va       += len(yb)

        tr_acc = tr_correct / n_tr
        va_acc = va_correct / n_va
        tr_l   = tr_loss / n_tr
        va_l   = va_loss / n_va
        lr_now = optimiser.param_groups[0]["lr"]

        log_rows.append([epoch, f"{tr_l:.4f}", f"{tr_acc:.4f}",
                         f"{va_l:.4f}", f"{va_acc:.4f}", f"{lr_now:.2e}"])

        if epoch % 10 == 0 or epoch == 1:
            print(f"Ep {epoch:3d}/{args.epochs}  "
                  f"tr={tr_l:.3f}/{tr_acc:.3f}  "
                  f"val={va_l:.3f}/{va_acc:.3f}  "
                  f"lr={lr_now:.1e}")

        # ── Checkpoint & early stopping ────────────────────────────────────────
        if va_l < best_val:
            best_val   = va_l
            no_improve = 0
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "val_loss": va_l, "val_acc": va_acc}, "checkpoints/best.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stop at epoch {epoch} (no improvement for {patience} epochs)")
                break

    # ── Test evaluation ────────────────────────────────────────────────────────
    ckpt = torch.load("checkpoints/best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    with torch.no_grad():
        logits = model(X_te.to(device))
        preds  = logits.argmax(1).cpu().numpy()

    from sklearn.metrics import classification_report, confusion_matrix
    print("\nTest results (best checkpoint):")
    print(classification_report(y_te.numpy(), preds, target_names=CLASS_NAMES))

    # Save training log
    with open("train_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])
        writer.writerows(log_rows)
    print("Training log saved to train_log.csv")

    # Export TorchScript for embedded deployment
    model.cpu()
    example = torch.randn(1, 6, 128)
    scripted = torch.jit.trace(model, example)
    scripted.save("checkpoints/model_scripted.pt")
    print("TorchScript model saved to checkpoints/model_scripted.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",   type=int,   default=80)
    p.add_argument("--batch",    type=int,   default=64)
    p.add_argument("--lr",       type=float, default=1e-3)
    p.add_argument("--dropout",  type=float, default=0.3)
    p.add_argument("--patience", type=int,   default=15)
    p.add_argument("--seed",     type=int,   default=42)
    train(p.parse_args())
