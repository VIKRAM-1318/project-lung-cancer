# Lung Cancer Classification — DenseNet Deep Learning Pipeline

> **Stack:** Python 3.8+, PyTorch 2.0+, DenseNet-121, Gradio 4.0, Docker  
> **Task:** Multi-class lung image classification (X-Ray / CT Scan)  
> **Classes:** 6 — Normal, Benign, Squamous Cell, Adenocarcinoma, Small Cell, Large Cell

---

## Overview

This repository implements a DenseNet-121 convolutional neural network for classifying lung X-ray and CT scan images into six diagnostic categories. The pipeline covers end-to-end ML engineering: training, evaluation, batch inference, REST API serving, and an interactive Gradio web interface — all containerised with Docker.

---

## Model Architecture

```mermaid
flowchart TD
    Input["Input Image\n224×224 RGB"]
    Dense["DenseNet-121 Backbone\n(pretrained ImageNet)"]
    Pool["Global Average Pool"]
    FC["Fully Connected\n1024 → 512 → 6"]
    Softmax["Softmax → Class Probabilities"]
    Output["Predicted Class\n+ Confidence %"]

    Input --> Dense --> Pool --> FC --> Softmax --> Output
```

---

## Training Pipeline

```mermaid
flowchart LR
    Raw["Raw Images\n(X-Ray / CT)"]
    Aug["Data Augmentation\n(Flip, Rotate, ColorJitter)"]
    Split["Train / Val / Test Split\n70% / 15% / 15%"]
    Train["train_model.py\n(AdamW + CosineAnnealing)"]
    Eval["Validation Loop\n(Accuracy + F1)"]
    Export["export_model.py\n→ best_model.pth"]

    Raw --> Aug --> Split
    Split --> Train --> Eval
    Eval --> Export
```

---

## Classification Classes

| Class | Description | Severity |
|-------|-------------|----------|
| Normal Lung Tissue | Healthy, no abnormalities | — |
| Benign Lung Tumors | Non-cancerous growths | Low |
| Squamous Cell Carcinoma | Epidermoid, slow-growing | High |
| Adenocarcinoma | Most common lung cancer type | High |
| Small Cell Carcinoma | Aggressive, fast-spreading | Critical |
| Large Cell Carcinoma | Undifferentiated, fast-growing | Critical |

---

## UI Layout — Gradio Web Interface

```
╔══════════════════════════════════════════════════════════╗
║  🫁 Lung Cancer Classifier                               ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  [Drop X-Ray or CT Scan image here]                      ║
║  ┌────────────────────────────────┐                      ║
║  │                                │                      ║
║  │       Image Preview            │                      ║
║  │                                │                      ║
║  └────────────────────────────────┘                      ║
║                   [Analyze Image]                        ║
║                                                          ║
║  RESULTS:                                                ║
║  ● Squamous Cell Carcinoma — 87.4% confidence            ║
║  ● Adenocarcinoma          — 10.1%                       ║
║  ● Normal                  —  2.5%                       ║
║                                                          ║
║  [Download Report PDF]                                   ║
╚══════════════════════════════════════════════════════════╝
```

---

## REST API (api.py)

| Endpoint | Method | Payload | Response |
|----------|--------|---------|----------|
| `/predict` | POST | `multipart/form-data` (image file) | `{class, confidence, probabilities[]}` |
| `/batch` | POST | `multipart/form-data` (zip of images) | `[{filename, class, confidence}]` |
| `/health` | GET | — | `{status: "ok", model_version}` |

```bash
# Single image prediction
curl -X POST http://localhost:8000/predict \
  -F "image=@chest_xray.png" \
  | python -m json.tool

# Expected response:
# {
#   "class": "Squamous Cell Carcinoma",
#   "confidence": 0.874,
#   "probabilities": [0.025, 0.000, 0.874, 0.101, 0.000, 0.000]
# }
```

---

## Project Structure

```
project-lung-cancer/
├── train_model.py         # Training loop, lr scheduling, checkpointing
├── inference.py           # Single-image prediction with confidence scores
├── batch_process.py       # Bulk folder inference → CSV report
├── calculations.py        # Metric utilities (F1, AUC, confusion matrix)
├── api.py                 # FastAPI REST server (predict + batch endpoints)
├── app.py                 # Gradio interactive UI
├── export_model.py        # Export trained weights → best_model.pth
├── generate_graphs.py     # Plot training curves, confusion matrix
├── report_generator.py    # PDF diagnostic report from inference output
├── best_model.pth         # Pre-trained DenseNet-121 weights
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Setup

```bash
# Install Python dependencies
pip install -r requirements.txt

# Train from scratch (requires GPU for reasonable speed)
python train_model.py --epochs 50 --batch-size 32 --lr 1e-4

# Run inference on a single image
python inference.py --image chest_scan.png --model best_model.pth

# Start REST API server
python api.py
# → http://localhost:8000/docs

# Launch Gradio UI
python app.py
# → http://localhost:7860
```

---

## Docker

```bash
# Build and start
docker compose up --build

# Services:
# - api  → localhost:8000  (FastAPI)
# - app  → localhost:7860  (Gradio)
```

---

## Model Performance

| Metric | Value |
|--------|-------|
| Overall Accuracy | See `classification_report.txt` |
| Macro F1 Score | See `classification_report.txt` |
| Training Duration | ~50 epochs on GPU |
| Checkpoint | `best_model.pth` (validation-best) |

Output plots from `generate_graphs.py`:
- `confusion_matrix.png` — per-class prediction heatmap
- `core_metrics.png` — accuracy and loss curves
- `model_parameters.png` — architecture summary
- `output_summary.png` — inference result visualization

---

## Security & Ethics

- Model outputs are for **research and educational purposes only**
- Not intended for clinical diagnosis without medical professional review
- No patient data is stored; image inference is stateless
- Docker containers run as non-root user
- API inputs validated (file type + size) before inference
