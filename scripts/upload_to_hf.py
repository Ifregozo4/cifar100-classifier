"""
Upload best_model.pth to a Hugging Face model repo (and optionally create it).

Prerequisites:
  1. Create a free account: https://huggingface.co/join
  2. Create a token (Write): https://huggingface.co/settings/tokens
  3. Login once:
       hf auth login
     or:
       set HF_TOKEN=hf_...

Usage (from project root):
  python scripts/upload_to_hf.py --username YOUR_HF_USERNAME
  python scripts/upload_to_hf.py --username YOUR_HF_USERNAME --repo cifar100-cnn
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from huggingface_hub import HfApi, create_repo, whoami


def main() -> None:
    p = argparse.ArgumentParser(description="Upload CIFAR-100 checkpoint to Hugging Face Hub")
    p.add_argument("--username", type=str, default=None, help="HF username (default: from whoami)")
    p.add_argument("--repo", type=str, default="cifar100-cnn", help="Model repo name")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(ROOT / "checkpoints" / "best_model.pth"),
        help="Path to .pth file",
    )
    p.add_argument("--private", action="store_true", help="Create a private model repo")
    args = p.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt}")

    try:
        me = whoami()
        print(f"Logged in as: {me.get('name') or me}")
    except Exception as exc:
        raise SystemExit(
            "Not logged in to Hugging Face.\n"
            "Run:\n"
            "  hf auth login\n"
            "or set environment variable HF_TOKEN to a Write token from:\n"
            "  https://huggingface.co/settings/tokens\n"
            f"({exc})"
        ) from exc

    username = args.username or me.get("name")
    if not username:
        raise SystemExit("Could not determine username; pass --username")

    repo_id = f"{username}/{args.repo}"
    api = HfApi()

    print(f"Ensuring model repo exists: {repo_id}")
    create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)

    card = ROOT / "modelcard" / "README.md"
    if card.exists():
        text = card.read_text(encoding="utf-8").replace("YOUR_HF_USER", username)
        api.upload_file(
            path_or_fileobj=text.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add model card",
        )
        print("  Uploaded model card README.md")

    print(f"Uploading {ckpt.name} ({ckpt.stat().st_size / 1e6:.1f} MB) ...")
    api.upload_file(
        path_or_fileobj=str(ckpt),
        path_in_repo="best_model.pth",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload best_model.pth (CIFAR-100 CNN)",
    )

    print()
    print("=" * 60)
    print(f"  Model page : https://huggingface.co/{repo_id}")
    print(f"  File       : https://huggingface.co/{repo_id}/blob/main/best_model.pth")
    print()
    print("  Local Gradio with Hub weights:")
    print(f'    $env:HF_MODEL_REPO="{repo_id}"')
    print("    python app.py")
    print()
    print("  For a Space, set variables:")
    print(f"    HF_MODEL_REPO = {repo_id}")
    print("    HF_MODEL_FILE = best_model.pth")
    print("=" * 60)


if __name__ == "__main__":
    main()
