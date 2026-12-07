#!/usr/bin/env python3
"""Training pipeline for 1D-CNN TLS encrypted traffic fingerprinting."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import FEATURE_MODES, create_dataloaders
from model import TrafficCNN1D, count_params


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint_compat(ckpt_path: str | Path, device: torch.device) -> dict[str, object]:
    """Load PyTorch checkpoint safely across PyTorch versions."""
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(ckpt_path, map_location=device)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return ``(avg_loss, accuracy)``."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            if is_train and optimizer is not None:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train and optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = int(targets.size(0))
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_size

    if total_samples == 0:
        return 0.0, 0.0
    return total_loss / total_samples, total_correct / total_samples


def save_training_curve(
    train_losses: list[float],
    val_losses: list[float],
    train_accs: list[float],
    val_accs: list[float],
    best_epoch: int,
    out_path: Path,
) -> None:
    """Plot and save 1x2 training/validation Loss and Accuracy curves."""
    epochs = list(range(1, len(train_losses) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)

    # Subplot 1: Loss
    axes[0].plot(epochs, train_losses, label="Train Loss", linewidth=2.0, color="#1f77b4")
    axes[0].plot(epochs, val_losses, label="Val Loss", linewidth=2.0, color="#ff7f0e")
    axes[0].axvline(best_epoch, linestyle="--", linewidth=1.2, color="#7f7f7f", label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    # Subplot 2: Accuracy
    axes[1].plot(
        epochs,
        [a * 100.0 for a in train_accs],
        label="Train Acc",
        linewidth=2.0,
        color="#2ca02c",
    )
    axes[1].plot(
        epochs,
        [a * 100.0 for a in val_accs],
        label="Val Acc",
        linewidth=2.0,
        color="#d62728",
    )
    axes[1].axvline(best_epoch, linestyle="--", linewidth=1.2, color="#7f7f7f", label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0.0, 102.0)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def train(args: argparse.Namespace) -> Path:
    """Execute end-to-end training, checkpoint selection, and curve visualization."""
    if args.epochs <= 0:
        raise ValueError("--epochs must be a positive integer.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, meta = create_dataloaders(
        npz_path=args.data,
        seq_len=args.seq_len,
        feature_mode=args.feature_mode,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    in_channels = int(meta["in_channels"])
    num_classes = int(meta["num_classes"])
    label_names = [str(name) for name in meta["label_names"]]  # type: ignore[union-attr]

    model = TrafficCNN1D(in_channels=in_channels, num_classes=num_classes).to(device)
    param_count = count_params(model)

    save_dir = Path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    best_ckpt_path = save_dir / "best_model.pt"
    curve_path = save_dir / "training_curve.png"

    print(f"[Train] Device: {device} | Parameters: {param_count:,}")
    print(
        f"[Train] Data: {args.data} | feature_mode={args.feature_mode} "
        f"(C={in_channels}, L={args.seq_len}) | splits={meta['split_sizes']}"
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 1

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()

        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)

        improved = (va_acc > best_val_acc) or (
            np.isclose(va_acc, best_val_acc) and va_loss < best_val_loss
        )
        marker = ""
        if improved:
            best_val_acc = va_acc
            best_val_loss = va_loss
            best_epoch = epoch
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "in_channels": in_channels,
                "num_classes": num_classes,
                "label_names": label_names,
                "feature_mode": str(args.feature_mode),
                "seq_len": int(args.seq_len),
                "iat_scale": float(meta["iat_scale"]),
                "seed": int(args.seed),
                "best_epoch": int(best_epoch),
                "best_val_acc": float(best_val_acc),
                "best_val_loss": float(best_val_loss),
            }
            torch.save(checkpoint, best_ckpt_path)
            marker = " *best*"

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs or improved:
            print(
                f"  Epoch {epoch:02d}/{args.epochs:02d} | "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc * 100:6.2f}% | "
                f"val_loss={va_loss:.4f} val_acc={va_acc * 100:6.2f}%{marker}"
            )

    save_training_curve(
        train_losses=train_losses,
        val_losses=val_losses,
        train_accs=train_accs,
        val_accs=val_accs,
        best_epoch=best_epoch,
        out_path=curve_path,
    )

    best_ckpt = load_checkpoint_compat(best_ckpt_path, device)
    model.load_state_dict(best_ckpt["model_state_dict"])  # type: ignore[arg-type]
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device, optimizer=None)

    print("-" * 74)
    print(
        f"[Train] Best Epoch: {best_epoch} | Best Val Acc: {best_val_acc * 100:.2f}% | "
        f"Test Acc: {test_acc * 100:.2f}% (test_loss={test_loss:.4f})"
    )
    print(f"[Train] Saved model: {best_ckpt_path}")
    print(f"[Train] Saved curve: {curve_path}")
    return best_ckpt_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 1D-CNN model for TLS encrypted traffic fingerprinting."
    )
    parser.add_argument("--data", type=str, required=True, help="Path to training .npz dataset.")
    parser.add_argument("--epochs", type=int, default=35, help="Number of training epochs (default: 35).")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size (default: 32).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate (default: 1e-3).")
    parser.add_argument(
        "--feature-mode",
        type=str,
        choices=list(FEATURE_MODES),
        default="signed_len",
        help="Input feature mode: 'signed_len' (1ch) or 'len_iat' (2ch).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="checkpoints",
        help="Directory to save best_model.pt and training_curve.png (default: checkpoints).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=128,
        help="Fixed packet sequence length (default: 128).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
