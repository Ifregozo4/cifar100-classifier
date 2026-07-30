# Deploying to Hugging Face Spaces

This project is ready to run as a **Gradio** Space. The Space config lives in the YAML
frontmatter at the top of `README.md`.

## 1. Create the Space

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Choose **Gradio** as the SDK
3. Create the Space (CPU is fine)

## 2. Upload the code

Either:

- **Git:** add the Space remote and push this repo, or  
- **Web UI:** upload `app.py`, `src/`, `samples/`, `requirements.txt`, `README.md`, etc.

You do **not** need to upload `data/` or `.venv/`.

## 3. Provide model weights

### Option A — File in the Space

Upload:

```text
checkpoints/best_model.pth
```

(Use [Git LFS](https://git-lfs.com/) if the file is large.)

### Option B — Separate model repo (recommended)

1. Create a **Model** repo on the Hub  
2. Upload `best_model.pth`  
3. In the Space → **Settings → Variables**, set:

| Name | Example |
|------|---------|
| `HF_MODEL_REPO` | `your-username/cifar100-cnn` |
| `HF_MODEL_FILE` | `best_model.pth` |

`app.py` will download the file via `huggingface_hub` on startup.

## 4. Wait for the build

The first build installs PyTorch and can take several minutes. When it finishes,
open the Space URL and try the example images.

## 5. Optional: private Space

Works the same way; only people with access can open the demo.

## Local parity check

```bash
pip install -r requirements.txt
# with weights present:
python app.py
```

If that works locally, the Space should work with the same files + weights.
