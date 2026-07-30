"""Shared helpers: device selection, seeding, checkpoint I/O."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from src.config import CHECKPOINT_DIR, BEST_MODEL_PATH, SEED
from src.model import create_model


def set_seed(seed: int = SEED) -> None:
    """Make runs more reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic CuDNN can slow training; keep default for speed


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_acc: float,
    path: Path | str = BEST_MODEL_PATH,
    extra: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_acc": val_acc,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    print(f"  -> Saved checkpoint (val_acc={val_acc:.2f}%) to {path}")


def resolve_checkpoint_path(
    path: Path | str | None = None,
    *,
    allow_hub: bool = True,
) -> Path:
    """
    Resolve a model checkpoint path for inference.

    Order:
      1. Explicit ``path`` if it exists
      2. ``CHECKPOINT_PATH`` env var
      3. Local ``checkpoints/best_model.pth``
      4. Download from Hugging Face Hub if ``HF_MODEL_REPO`` is set
         (filename from ``HF_MODEL_FILE``, default ``best_model.pth``)
    """
    import os

    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    env_path = os.environ.get("CHECKPOINT_PATH")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(Path(BEST_MODEL_PATH))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    if allow_hub:
        repo_id = os.environ.get("HF_MODEL_REPO", "").strip()
        if repo_id:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise FileNotFoundError(
                    "Checkpoint not found locally and huggingface_hub is not installed.\n"
                    "Install it with: pip install huggingface_hub"
                ) from exc
            filename = os.environ.get("HF_MODEL_FILE", "best_model.pth")
            downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
            return Path(downloaded)

    raise FileNotFoundError(
        f"No checkpoint found (tried: {', '.join(str(c) for c in candidates)}).\n"
        "Train the model first:\n"
        "  python train.py\n"
        "or set HF_MODEL_REPO / CHECKPOINT_PATH, or place weights at:\n"
        f"  {BEST_MODEL_PATH}"
    )


def load_model_for_inference(
    path: Path | str | None = None,
    device: torch.device | None = None,
    num_classes: int = 100,
) -> torch.nn.Module:
    """Load weights from a checkpoint and return an eval-mode model."""
    device = device or get_device()
    ckpt_path = resolve_checkpoint_path(path)
    print(f"  Loading weights from: {ckpt_path}")

    model = create_model(num_classes=num_classes, device=device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


def ensure_dirs() -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
