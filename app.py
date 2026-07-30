"""
Gradio web app for CIFAR-100 image classification.

Loads the best trained checkpoint and predicts top-5 classes for any uploaded image.

Usage:
    python app.py
    python app.py --share              # temporary public Gradio link
    python app.py --checkpoint path.pth

Hugging Face Spaces:
    - Deploy this repo as a Gradio Space (see README frontmatter).
    - Place best_model.pth under checkpoints/ or set HF_MODEL_REPO.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import gradio as gr
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import BEST_MODEL_PATH, CIFAR100_CLASSES, NUM_CLASSES, PROJECT_ROOT
from src.data import get_inference_transform
from src.utils import get_device, load_model_for_inference

# Module-level state (set in main / on Spaces startup)
_model: torch.nn.Module | None = None
_device: torch.device | None = None
_transform = get_inference_transform()

SAMPLES_DIR = PROJECT_ROOT / "samples"

# Prefer a short, recognizable set for the demo grid
EXAMPLE_NAMES = [
    "apple.png",
    "tiger.png",
    "bus.png",
    "rabbit.png",
    "motorcycle.png",
    "skyscraper.png",
    "telephone.png",
    "pear.png",
]


def get_example_paths() -> list[str]:
    """Return existing sample image paths for Gradio Examples."""
    paths: list[str] = []
    if not SAMPLES_DIR.is_dir():
        return paths
    for name in EXAMPLE_NAMES:
        p = SAMPLES_DIR / name
        if p.exists():
            paths.append(str(p))
    # Fallback: any PNG in samples/
    if not paths:
        paths = sorted(str(p) for p in SAMPLES_DIR.glob("*.png"))
    return paths


def predict(image: Image.Image | None) -> dict[str, float]:
    """
    Run inference on an uploaded image.

    Returns a dict mapping class name -> confidence (0–1) for Gradio Label.
    """
    if image is None:
        return {}

    assert _model is not None and _device is not None

    # Ensure RGB (handles PNG with alpha, grayscale, etc.)
    image = image.convert("RGB")
    tensor = _transform(image).unsqueeze(0).to(_device)

    with torch.no_grad():
        logits = _model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)

    topk = torch.topk(probs, k=5)
    results = {
        CIFAR100_CLASSES[idx.item()].replace("_", " ").title(): float(score)
        for score, idx in zip(topk.values, topk.indices)
    }
    return results


def build_ui() -> gr.Blocks:
    """Clean, modern Gradio interface for demos."""
    custom_css = """
    .gradio-container {
        max-width: 960px !important;
        margin: auto;
    }
    footer { visibility: hidden; }
    """

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
    )

    with gr.Blocks(title="CIFAR-100 Classifier", theme=theme, css=custom_css) as demo:
        gr.Markdown(
            """
            # CIFAR-100 Image Classifier
            Upload any image (or click an example) and get the **top 5** predicted classes
            from a custom CNN trained on
            [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html)
            (100 categories: animals, vehicles, household objects, and more).
            """
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=1):
                image_in = gr.Image(
                    type="pil",
                    label="Upload an image",
                    height=360,
                    sources=["upload", "clipboard", "webcam"],
                )
                with gr.Row():
                    clear_btn = gr.Button("Clear", variant="secondary")
                    submit_btn = gr.Button("Classify", variant="primary", scale=2)

            with gr.Column(scale=1):
                label_out = gr.Label(
                    label="Top 5 predictions",
                    num_top_classes=5,
                    show_label=True,
                )
                gr.Markdown(
                    """
                    ### Tips
                    - Best results on clear, centered subjects (similar to CIFAR photos)
                    - Any resolution works — images are resized to **32×32** for the model
                    - Confidence is a softmax probability over all **100** classes
                    """
                )

        example_paths = get_example_paths()
        if example_paths:
            gr.Examples(
                examples=example_paths,
                inputs=image_in,
                outputs=label_out,
                fn=predict,
                cache_examples=False,
                label="Try an example (from CIFAR-100 test set)",
                examples_per_page=8,
            )

        def clear_outputs():
            return None, {}

        clear_btn.click(fn=clear_outputs, inputs=None, outputs=[image_in, label_out])
        submit_btn.click(fn=predict, inputs=image_in, outputs=label_out)
        image_in.change(fn=predict, inputs=image_in, outputs=label_out)

        gr.Markdown(
            """
            ---
            *Model: multi-block CNN (Conv + BatchNorm + ReLU) · Loss: CrossEntropy · Optimizer: AdamW*  
            *Train locally with `python train.py` · Resume with `python train.py --resume`*
            """
        )

    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CIFAR-100 Gradio demo")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=f"Path to model checkpoint (default: {BEST_MODEL_PATH} or HF_MODEL_REPO)",
    )
    p.add_argument("--host", type=str, default="127.0.0.1", help="Server host")
    p.add_argument("--port", type=int, default=7860, help="Server port")
    p.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    return p.parse_args()


def init_model(checkpoint: str | Path | None = None) -> None:
    """Load model into module globals (used by local CLI and HF Spaces)."""
    global _model, _device
    _device = get_device()
    _model = load_model_for_inference(
        path=checkpoint,
        device=_device,
        num_classes=NUM_CLASSES,
    )


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  CIFAR-100 Gradio App")
    print("=" * 60)

    try:
        init_model(args.checkpoint)
    except FileNotFoundError as e:
        print(f"\n{e}")
        raise SystemExit(1) from e

    # Hugging Face Spaces set SPACE_ID and expect 0.0.0.0
    on_spaces = bool(os.environ.get("SPACE_ID") or os.environ.get("SYSTEM") == "spaces")
    host = "0.0.0.0" if on_spaces else args.host

    print(f"  Device    : {_device}")
    print(f"  Host      : {host}:{args.port}")
    print("  Model loaded. Starting UI...\n")

    demo = build_ui()
    demo.launch(
        server_name=host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
