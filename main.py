"""
Single entry point for the CIFAR-100 project.

Commands:
    python main.py train              # train model & save best checkpoint
    python main.py serve              # launch Gradio web UI
    python main.py all                # train, then launch the UI
    python main.py train --epochs 20  # pass-through args to train/serve
"""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CIFAR-100 CNN: train and/or serve with Gradio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train
  python main.py train --epochs 40 --batch-size 64
  python main.py serve
  python main.py serve --share
  python main.py all --epochs 25
        """,
    )
    parser.add_argument(
        "command",
        choices=["train", "serve", "all"],
        help="train = fit model | serve = Gradio UI | all = train then serve",
    )
    # Remaining args are forwarded to train.py / app.py
    args, remaining = parser.parse_known_args()

    # Ensure project root is on sys.path when run as a script
    from pathlib import Path

    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    if args.command in ("train", "all"):
        # Rebuild argv so train.parse_args() sees only training flags
        sys.argv = ["train.py", *remaining]
        from train import main as train_main

        train_main()

    if args.command in ("serve", "all"):
        if args.command == "all":
            # For "all", only forward serve-relevant flags if present
            serve_flags = []
            skip_next = False
            train_only = {
                "--epochs",
                "--batch-size",
                "--lr",
                "--weight-decay",
                "--num-workers",
                "--seed",
            }
            i = 0
            while i < len(remaining):
                tok = remaining[i]
                if tok in train_only:
                    i += 2  # flag + value
                    continue
                if tok.startswith("--epochs=") or tok.startswith("--batch-size="):
                    i += 1
                    continue
                if tok.startswith("--lr=") or tok.startswith("--weight-decay="):
                    i += 1
                    continue
                if tok.startswith("--num-workers=") or tok.startswith("--seed="):
                    i += 1
                    continue
                serve_flags.append(tok)
                i += 1
            sys.argv = ["app.py", *serve_flags]
        else:
            sys.argv = ["app.py", *remaining]

        from app import main as app_main

        app_main()


if __name__ == "__main__":
    main()
