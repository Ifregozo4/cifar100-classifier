# CIFAR-100 Image Classifier

End-to-end **PyTorch** project: train a compact CNN on
[CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) (100 classes), then demo it
with a **Gradio** web UI that shows **top-5** predictions and confidences.

**Repository:** [github.com/Ifregozo4/cifar100-classifier](https://github.com/Ifregozo4/cifar100-classifier)

| | |
|---|---|
| **Task** | Image classification (100 fine labels) |
| **Model** | Custom CNN (Conv + BatchNorm + ReLU + FC) |
| **UI** | Gradio (upload / webcam / examples) |
| **Best val accuracy** | **66.45%** (epoch 29) |
| **Weights** | [Download `best_model.pth` from Releases](https://github.com/Ifregozo4/cifar100-classifier/releases) |

> CIFAR-100 is hard (100 classes, 32×32 images). Random chance is **1%**.

---

## Quick start

### 1. Clone

```bash
git clone https://github.com/Ifregozo4/cifar100-classifier.git
cd cifar100-classifier
```

### 2. Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Download trained weights

Weights are **not** in the git tree (too large). Get them from GitHub Releases:

1. Open: https://github.com/Ifregozo4/cifar100-classifier/releases  
2. Download **`best_model.pth`**  
3. Place it here:

```text
cifar100-classifier/checkpoints/best_model.pth
```

### 4. Run the Gradio app

```bash
python app.py
```

Open **http://127.0.0.1:7860** — upload an image or click an example.

**Temporary public link** (no extra hosting):

```bash
python app.py --share
```

---

## Train your own model

```bash
# Fresh train (downloads CIFAR-100 on first run)
python train.py --epochs 30 --num-workers 0

# Continue from best checkpoint
python train.py --resume --epochs 15 --num-workers 0

# Or via main entry point
python main.py train --resume --epochs 15
```

Best weights are saved to `checkpoints/best_model.pth`.

Train then open the UI:

```bash
python main.py all --epochs 15
```

---

## Project layout

```
cifar100-classifier/
├── app.py                 # Gradio web UI
├── train.py               # Train / resume + best-checkpoint save
├── main.py                # train | serve | all
├── requirements.txt
├── README.md
├── samples/               # Example images for the UI
├── scripts/
│   └── export_samples.py  # Rebuild samples/ from CIFAR-100
├── checkpoints/           # put best_model.pth here (from Releases)
├── data/                  # CIFAR-100 cache (auto-created; not in git)
└── src/
    ├── config.py
    ├── data.py
    ├── model.py
    └── utils.py
```

---

## Sharing this project (GitHub)

This is the main way to share:

| Piece | Where |
|-------|--------|
| Code | This repository |
| Model weights | [GitHub Releases](https://github.com/Ifregozo4/cifar100-classifier/releases) |
| Live demo | Run locally, or `python app.py --share` for a temporary public URL |

### Publish / update weights as a Release

1. https://github.com/Ifregozo4/cifar100-classifier/releases/new  
2. Tag e.g. `v1.0.0`  
3. Title e.g. `Best model — 66.45% val (epoch 29)`  
4. Attach `checkpoints/best_model.pth`  
5. Publish  

Do **not** commit large `.pth` files into the main branch (they are gitignored).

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
python train.py --resume --epochs 15 --lr 0.0003 --num-workers 0
```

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

## Gradio examples

The UI loads PNGs from `samples/` (CIFAR-100 test crops). Rebuild anytime:

```bash
python scripts/export_samples.py
```

---

## Requirements

- Python **3.10+** recommended  
- See `requirements.txt` (`torch`, `torchvision`, `gradio`, `Pillow`, `numpy`, `tqdm`, `huggingface_hub`)

**GPU tip:** install a CUDA build of PyTorch from [pytorch.org](https://pytorch.org) first, then `pip install -r requirements.txt`.

---

## License

MIT for this project code. CIFAR-100 is provided by its original authors under their terms.
