"""
Train a CNN on CIFAR-100 and save the best validation checkpoint.

Usage:
    python train.py
    python train.py --epochs 40 --batch-size 64 --lr 0.001
    python train.py --resume --epochs 12   # continue from best checkpoint
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.config import (
    BEST_MODEL_PATH,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    NUM_CLASSES,
    NUM_WORKERS,
    WEIGHT_DECAY,
)
from src.data import get_dataloaders
from src.model import create_model
from src.utils import ensure_dirs, get_device, save_checkpoint, set_seed


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [train]", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{100.0 * correct / total:.1f}%")

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [val]  ", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{100.0 * correct / total:.1f}%")

    return running_loss / total, 100.0 * correct / total


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CIFAR-100 CNN")
    p.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=(
            f"Epochs to train (default: {EPOCHS}). "
            "With --resume this is additional epochs from the checkpoint."
        ),
    )
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE, help=f"Batch size (default: {BATCH_SIZE})")
    p.add_argument("--lr", type=float, default=LEARNING_RATE, help=f"Learning rate (default: {LEARNING_RATE})")
    p.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY, help="AdamW weight decay")
    p.add_argument("--num-workers", type=int, default=NUM_WORKERS, help="DataLoader workers")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument(
        "--resume",
        action="store_true",
        help=f"Continue from checkpoint at {BEST_MODEL_PATH}",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(BEST_MODEL_PATH),
        help="Checkpoint path used with --resume",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dirs()
    device = get_device()

    start_epoch = 1
    best_val_acc = 0.0
    history: list[dict] = []
    ckpt_path = Path(args.checkpoint)

    print("=" * 60)
    print("  CIFAR-100 CNN Training")
    print("=" * 60)
    print(f"  Device       : {device}")
    print(f"  Epochs       : {args.epochs}" + (" (additional)" if args.resume else ""))
    print(f"  Batch size   : {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Weight decay : {args.weight_decay}")
    print(f"  Resume       : {args.resume}")
    print(f"  Checkpoint   : {ckpt_path}")
    print("=" * 60)

    print("\n[1/3] Loading CIFAR-100 (downloads on first run)...")
    train_loader, val_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"  Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    print("\n[2/3] Building model...")
    model = create_model(num_classes=NUM_CLASSES, device=device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.resume:
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Cannot resume: no checkpoint at {ckpt_path}\n"
                "Train once without --resume first."
            )
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                # Re-apply CLI learning rate so continued training is not stuck at eta_min
                for group in optimizer.param_groups:
                    group["lr"] = args.lr
            except Exception as exc:  # noqa: BLE001
                print(f"  Warning: could not restore optimizer ({exc}); using fresh AdamW.")
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_val_acc = float(checkpoint.get("val_acc", 0.0))
        history = list(checkpoint.get("history") or [])
        print(
            f"  Resumed from epoch {start_epoch - 1} "
            f"(best val_acc so far: {best_val_acc:.2f}%)"
        )

    end_epoch = start_epoch + args.epochs - 1
    # Fresh cosine schedule over this training segment
    scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-6)

    print(f"\n[3/3] Training epochs {start_epoch}..{end_epoch}...\n")
    t0 = time.time()

    for epoch in range(start_epoch, end_epoch + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, end_epoch
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch, end_epoch
        )
        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": lr_now,
            }
        )

        star = " *" if val_acc > best_val_acc else ""
        print(
            f"Epoch {epoch:3d}/{end_epoch} | "
            f"train loss {train_loss:.4f} acc {train_acc:5.2f}% | "
            f"val loss {val_loss:.4f} acc {val_acc:5.2f}% | "
            f"lr {lr_now:.2e}{star}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model,
                optimizer,
                epoch,
                val_acc,
                path=BEST_MODEL_PATH,
                extra={"history": history},
            )

    # Always keep a latest snapshot so resume works even if val never improved
    latest_path = BEST_MODEL_PATH.parent / "latest_model.pth"
    save_checkpoint(
        model,
        optimizer,
        end_epoch,
        best_val_acc,
        path=latest_path,
        extra={"history": history, "note": "latest weights (not necessarily best val)"},
    )

    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print(f"  Training finished in {elapsed / 60:.1f} min")
    print(f"  Best validation accuracy: {best_val_acc:.2f}%")
    print(f"  Best model saved to: {BEST_MODEL_PATH}")
    print(f"  Latest weights: {latest_path}")
    print("=" * 60)
    print("\nNext: launch the Gradio demo with:")
    print("  python app.py")
    print("  or:  python main.py serve")


if __name__ == "__main__":
    main()
