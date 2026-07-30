---
license: mit
library_name: pytorch
tags:
  - image-classification
  - cifar100
  - cnn
  - computer-vision
  - pytorch
datasets:
  - cifar100
metrics:
  - accuracy
pipeline_tag: image-classification
---

# CIFAR-100 CNN Classifier

Custom convolutional neural network trained on
[CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) (100 fine-grained classes).

## Checkpoint

| Field | Value |
|-------|--------|
| File | `best_model.pth` |
| Validation accuracy | **66.45%** |
| Epoch | 29 |
| Framework | PyTorch |

## Architecture

Multi-stage CNN: Conv3×3 → BatchNorm → ReLU blocks (64→128→256→512 channels),
AdaptiveAvgPool, then FC 512→256→100 with dropout.

## Training (summary)

- Optimizer: AdamW + cosine LR
- Loss: CrossEntropy with label smoothing
- Augmentation: random crop, horizontal flip, color jitter, CIFAR-100 normalize

## Usage

### With this project’s Gradio app

```bash
git clone https://github.com/Ifregozo4/cifar100-classifier
cd cifar100-classifier
pip install -r requirements.txt

# Download weights automatically:
set HF_MODEL_REPO=YOUR_HF_USER/cifar100-cnn
python app.py
```

Or download `best_model.pth` into `checkpoints/best_model.pth` and run `python app.py`.

### Load in Python

```python
import torch
from huggingface_hub import hf_hub_download

path = hf_hub_download(repo_id="YOUR_HF_USER/cifar100-cnn", filename="best_model.pth")
ckpt = torch.load(path, map_location="cpu", weights_only=False)
# ckpt["model_state_dict"], ckpt["val_acc"], ckpt["epoch"]
```

## Code

Full training + Gradio UI: [github.com/Ifregozo4/cifar100-classifier](https://github.com/Ifregozo4/cifar100-classifier)

## License

MIT (code). CIFAR-100 remains under its original terms.
