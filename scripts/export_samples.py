"""
Export a few CIFAR-100 test images into samples/ for Gradio Examples.

Usage (from project root):
    python scripts/export_samples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image
from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR  # noqa: E402

# label_index -> filename stem
WANTED = {
    0: "apple",
    1: "aquarium_fish",
    9: "bottle",
    13: "bus",
    20: "chair",
    36: "hamster",
    47: "maple_tree",
    48: "motorcycle",
    57: "pear",
    65: "rabbit",
    76: "skyscraper",
    81: "streetcar",
    86: "telephone",
    88: "tiger",
    90: "train",
}


def main() -> None:
    out = ROOT / "samples"
    out.mkdir(parents=True, exist_ok=True)

    ds = datasets.CIFAR100(root=str(DATA_DIR), train=False, download=True)
    found: dict[int, Image.Image] = {}
    for img, label in ds:
        if label in WANTED and label not in found:
            found[label] = img
        if len(found) == len(WANTED):
            break

    for label, name in WANTED.items():
        if label not in found:
            print(f"skip missing class {name}")
            continue
        path = out / f"{name}.png"
        # Nearest upscale keeps the classic CIFAR pixel look in the UI
        found[label].resize((128, 128), Image.NEAREST).save(path)
        print(f"wrote {path.relative_to(ROOT)}")

    print(f"done ({len(found)} images)")


if __name__ == "__main__":
    main()
