# Hugging Face: model + Gradio Space

This project includes scripts to upload the **model** and the **Space** from PowerShell.

YAML Space config is at the top of `README.md` (`sdk: gradio`, `app_file: app.py`).

---

## 0. One-time login

1. Account: https://huggingface.co/join  
2. Create a **Write** token: https://huggingface.co/settings/tokens  
3. In PowerShell (project venv):

```powershell
cd C:\Users\ifregozo\cifar100-classifier
.\.venv\Scripts\activate
hf auth login
```

Paste the token when prompted (or use browser login if offered).

Check:

```powershell
hf auth whoami
```

---

## 1. Upload the best model (recommended first)

```powershell
cd C:\Users\ifregozo\cifar100-classifier
.\.venv\Scripts\activate

# Replace YOUR_HF_USER with your Hugging Face username
python scripts/upload_to_hf.py --username YOUR_HF_USER
```

This creates `YOUR_HF_USER/cifar100-cnn` and uploads:

- `best_model.pth` (epoch 29, **66.45%** val)
- model card `README.md`

Page: `https://huggingface.co/YOUR_HF_USER/cifar100-cnn`

### Use weights locally from the Hub

```powershell
$env:HF_MODEL_REPO="YOUR_HF_USER/cifar100-cnn"
python app.py
```

---

## 2. Deploy the Gradio Space

```powershell
python scripts/upload_space_to_hf.py --username YOUR_HF_USER --model-repo YOUR_HF_USER/cifar100-cnn
```

Space URL: `https://huggingface.co/spaces/YOUR_HF_USER/cifar100-classifier`

If the build can’t find weights, open the Space → **Settings → Variables** and set:

| Name | Value |
|------|--------|
| `HF_MODEL_REPO` | `YOUR_HF_USER/cifar100-cnn` |
| `HF_MODEL_FILE` | `best_model.pth` |

First build can take several minutes (PyTorch install).

---

## Manual alternative (no scripts)

### Model only
1. https://huggingface.co/new-model → name e.g. `cifar100-cnn`  
2. Upload `checkpoints/best_model.pth`

### Space only
1. https://huggingface.co/new-space → Gradio SDK  
2. Upload `app.py`, `src/`, `samples/`, `requirements.txt`, `README.md`  
3. Set `HF_MODEL_REPO` / `HF_MODEL_FILE` as above  

---

## Local parity check

```powershell
pip install -r requirements.txt
python app.py
```

If that works with a local or Hub checkpoint, the Space should work too.
