"""CIFAR-100 data loading and augmentation."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import DATA_DIR, IMAGE_SIZE, MEAN, STD, BATCH_SIZE, NUM_WORKERS


def get_train_transform() -> transforms.Compose:
    """Training augmentations: random crop, flip, and normalize."""
    return transforms.Compose(
        [
            transforms.RandomCrop(IMAGE_SIZE, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def get_eval_transform() -> transforms.Compose:
    """Eval / inference: tensor + normalize only."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def get_inference_transform() -> transforms.Compose:
    """
    Preprocess an arbitrary uploaded image for the model.
    Resize to 32x32, convert to RGB tensor, and normalize with CIFAR-100 stats.
    """
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def get_dataloaders(
    data_dir: Path | str = DATA_DIR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> tuple[DataLoader, DataLoader]:
    """
    Download CIFAR-100 if needed and return train / test loaders.

    torchvision's CIFAR-100 test set is used as the validation set
    (standard practice when no separate val split is provided).
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_set = datasets.CIFAR100(
        root=str(data_dir),
        train=True,
        download=True,
        transform=get_train_transform(),
    )
    val_set = datasets.CIFAR100(
        root=str(data_dir),
        train=False,
        download=True,
        transform=get_eval_transform(),
    )

    # Windows: pin_memory helps when CUDA is available; num_workers can be 0 if needed
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader
