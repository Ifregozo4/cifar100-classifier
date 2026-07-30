---
title: CIFAR-100 CNN Classifier
emoji: 🖼️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
license: mit
short_description: Top-5 CIFAR-100 image classification with a custom PyTorch CNN
---

# CIFAR-100 Image Classifier

End-to-end **PyTorch** project: train a compact CNN on
[CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) (100 classes), then demo it
with a **Gradio** web UI that shows **top-5** predictions and confidences.

| | |
|---|---|
| **Task** | Image classification (100 fine labels) |
| **Model** | Custom CNN (Conv + BatchNorm + ReLU + FC) |
| **UI** | Gradio (upload / webcam / examples) |
| **Demo accuracy** | ~33% val @ 5 epochs (CPU demo run; improves with more training) |

> CIFAR-100 is hard (100 classes, 32×32 images). Random chance is **1%**. A short
> demo train is enough for the UI; train longer for stronger predictions.

---

## Quick start (local)

```bash
cd cifar100-classifier
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### Train

```bash
# Fresh train (downloads CIFAR-100 on first run)
python train.py --epochs 15 --num-workers 0

# Continue from best checkpoint
python train.py --resume --epochs 10 --num-workers 0

# Or
python main.py train --resume --epochs 10
```

Best weights are saved to `checkpoints/best_model.pth`.

### Run the Gradio app

```bash
python app.py
# temporary public link:
python app.py --share
```

Open **http://127.0.0.1:7860**, click an example, or upload your own image.

### Train then serve

```bash
python main.py all --epochs 15
```

---

## Project layout

```
cifar100-classifier/
├── app.py                 # Gradio UI (also HF Spaces entrypoint)
├── train.py               # Train / resume + best-checkpoint save
├── main.py                # train | serve | all
├── requirements.txt
├── README.md              # This file (includes HF Space frontmatter)
├── samples/               # Example images for the UI
├── scripts/
│   └── export_samples.py  # Rebuild samples/ from CIFAR-100
├── checkpoints/           # best_model.pth (not committed)
├── data/                  # CIFAR-100 cache (not committed)
└── src/
    ├── config.py
    ├── data.py
    ├── model.py
    └── utils.py
```

---

## Sharing this project

### Option A — Temporary demo link (fastest)

```bash
python app.py --share
```

Gradio prints a `*.gradio.live` URL (expires after a while). Great for class presentations.

### Option B — GitHub

1. Create a new repo and push this folder (see `.gitignore` — `data/` and `*.pth` stay out).
2. Upload `checkpoints/best_model.pth` as a **GitHub Release** asset (or to Hugging Face Hub).
3. In the Release notes, tell users:

   ```text
   Download best_model.pth → place it at checkpoints/best_model.pth
   pip install -r requirements.txt
   python app.py
   ```

### Option C — Hugging Face Space (best permanent demo)

1. Create a **Gradio** Space: https://huggingface.co/new-space  
2. Push this repository to the Space (or connect the GitHub repo).  
3. Include the model weights:

   - **Simple:** upload `checkpoints/best_model.pth` to the Space (enable Git LFS if large), **or**
   - **Cleaner:** upload weights to a **Model** repo, then in the Space settings add:

     | Variable | Value |
     |----------|--------|
     | `HF_MODEL_REPO` | `your-username/cifar100-cnn` |
     | `HF_MODEL_FILE` | `best_model.pth` |

4. The Space runs `app.py` automatically (see YAML frontmatter at the top of this README).

**Space tip:** free CPU Spaces work; inference is light. First build installs PyTorch and may take a few minutes.

### Option D — Hugging Face Model Hub (weights only)

```bash
# After installing: pip install huggingface_hub
huggingface-cli login
# Create a model repo in the web UI, then:
huggingface-cli upload your-username/cifar100-cnn checkpoints/best_model.pth best_model.pth
```

Others can download and run:

```bash
set HF_MODEL_REPO=your-username/cifar100-cnn   # Windows PowerShell: $env:HF_MODEL_REPO="..."
python app.py
```

---

## Gradio examples

The UI loads PNGs from `samples/` (CIFAR-100 test crops, upscaled for display).

Rebuild them anytime (needs dataset under `data/`):

```bash
python scripts/export_samples.py
```

---

## Training details

| Item | Default |
|------|---------|
| Augmentation | RandomCrop(+pad), HorizontalFlip, ColorJitter, Normalize |
| Loss | CrossEntropy + label smoothing (0.1) |
| Optimizer | AdamW (`lr=1e-3`, `weight_decay=5e-4`) |
| Schedule | Cosine annealing |
| Checkpoint | Best **validation** accuracy → `checkpoints/best_model.pth` |

```bash
python train.py --epochs 30 --batch-size 128 --lr 0.001
python train.py --resume --epochs 12 --num-workers 0
```

On CPU, expect roughly a few minutes per epoch depending on hardware.

---

## Model (short)

| Stage | Channels | Spatial (approx.) |
|-------|----------|-------------------|
| Conv blocks ×2 | 64 | 32 → 16 |
| Conv blocks ×2 | 128 | 16 → 8 |
| Conv blocks ×2 | 256 | 8 → 4 |
| Conv blocks ×2 | 512 | 4 → 2 |
| AdaptiveAvgPool + FC | 512 → 256 → 100 | — |

Each conv block: **Conv 3×3 → BatchNorm → ReLU** (+ MaxPool where noted).

---

## Environment variables (optional)

| Variable | Purpose |
|----------|---------|
| `CHECKPOINT_PATH` | Absolute/relative path to a `.pth` file |
| `HF_MODEL_REPO` | Hugging Face model id for weight download |
| `HF_MODEL_FILE` | Filename in that repo (default `best_model.pth`) |

---

## Requirements

- Python **3.10+** recommended  
- See `requirements.txt` (`torch`, `torchvision`, `gradio`, `Pillow`, `numpy`, `tqdm`, `huggingface_hub`)

**GPU tip:** install a CUDA build of PyTorch from [pytorch.org](https://pytorch.org) first, then `pip install -r requirements.txt`.

---

## License

MIT for this project code. CIFAR-100 is provided by its original authors under their terms.
