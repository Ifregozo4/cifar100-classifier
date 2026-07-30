"""
Create/update a Gradio Space and upload the app code (weights via model repo).

Prerequisites: same HF login as upload_to_hf.py

Usage:
  python scripts/upload_space_to_hf.py --username YOUR_HF_USERNAME --model-repo YOUR_HF_USERNAME/cifar100-cnn
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, create_repo, whoami

ROOT = Path(__file__).resolve().parent.parent

# Files/dirs to include in the Space (no data/, no venv, no large checkpoints)
INCLUDE_FILES = [
    "app.py",
    "requirements.txt",
    "README.md",
    "SPACE.md",
    "train.py",
    "main.py",
    "src/__init__.py",
    "src/config.py",
    "src/data.py",
    "src/model.py",
    "src/utils.py",
    "scripts/export_samples.py",
    "checkpoints/.gitkeep",
]

INCLUDE_GLOBS = [
    "samples/*.png",
    "samples/README.md",
]


def collect_files() -> list[tuple[Path, str]]:
    """Return list of (local_path, path_in_repo)."""
    pairs: list[tuple[Path, str]] = []
    for rel in INCLUDE_FILES:
        p = ROOT / rel
        if p.exists():
            pairs.append((p, rel.replace("\\", "/")))
    for pattern in INCLUDE_GLOBS:
        for p in ROOT.glob(pattern):
            rel = p.relative_to(ROOT).as_posix()
            pairs.append((p, rel))
    return pairs


def main() -> None:
    p = argparse.ArgumentParser(description="Upload Gradio Space for CIFAR-100 app")
    p.add_argument("--username", type=str, default=None)
    p.add_argument("--space", type=str, default="cifar100-classifier", help="Space repo name")
    p.add_argument(
        "--model-repo",
        type=str,
        required=True,
        help="HF model id that hosts best_model.pth, e.g. user/cifar100-cnn",
    )
    p.add_argument("--private", action="store_true")
    args = p.parse_args()

    try:
        me = whoami()
    except Exception as exc:
        raise SystemExit(
            "Not logged in. Run: hf auth login\n"
            f"({exc})"
        ) from exc

    username = args.username or me.get("name")
    space_id = f"{username}/{args.space}"
    api = HfApi()

    print(f"Creating Space: {space_id}")
    create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="gradio",
        private=args.private,
        exist_ok=True,
    )

    # README frontmatter already targets app.py — ensure model env note is in a small file
    env_note = ROOT / "scripts" / "_space_env.txt"
    env_note.write_text(
        f"HF_MODEL_REPO={args.model_repo}\nHF_MODEL_FILE=best_model.pth\n",
        encoding="utf-8",
    )

    files = collect_files()
    print(f"Uploading {len(files)} files...")
    for local, remote in files:
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=remote,
            repo_id=space_id,
            repo_type="space",
            commit_message=f"Add {remote}",
        )
        print(f"  + {remote}")

    # Space secrets/variables must be set in the UI for free accounts often;
    # also drop a hint file for the user.
    api.upload_file(
        path_or_fileobj=f"Set these in Space Settings → Variables:\n\nHF_MODEL_REPO={args.model_repo}\nHF_MODEL_FILE=best_model.pth\n".encode(),
        path_in_repo="SPACE_VARIABLES.txt",
        repo_id=space_id,
        repo_type="space",
        commit_message="Add SPACE_VARIABLES hint",
    )

    # Try to set variables via API (works if token has permission)
    try:
        api.add_space_variable(space_id, "HF_MODEL_REPO", args.model_repo)
        api.add_space_variable(space_id, "HF_MODEL_FILE", "best_model.pth")
        print("  Set HF_MODEL_REPO / HF_MODEL_FILE space variables via API")
    except Exception as exc:
        print(f"  Note: set Space variables manually ({exc})")

    print()
    print("=" * 60)
    print(f"  Space URL : https://huggingface.co/spaces/{space_id}")
    print(f"  Model     : https://huggingface.co/{args.model_repo}")
    print()
    print("  If the Space fails to find weights, open Settings → Variables and add:")
    print(f"    HF_MODEL_REPO = {args.model_repo}")
    print("    HF_MODEL_FILE = best_model.pth")
    print("=" * 60)

    env_note.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
