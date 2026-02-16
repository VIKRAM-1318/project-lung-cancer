# Lung Cancer Classification with DenseNet

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Gradio](https://img.shields.io/badge/Gradio-4.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**AI-Powered Lung Cancer Detection from X-Ray and CT Scan Images**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Training](#-training) • [Web Interface](#-web-interface)

</div>

---

## 🎯 Overview

This project implements a **DenseNet-based deep learning model** for classifying lung X-ray and CT scan images into 6 categories:

| Class | Description |
|-------|-------------|
| 🟢 **Normal Lung Tissue** | Healthy lung without abnormalities |
| 🟡 **Benign Lung Tumors** | Non-cancerous growths |
| 🔴 **Malignant Lung Tumors** | Cancerous tumors |
| 🩸 **Lung Adenocarcinoma** | Most common type of lung cancer |
| 🟣 **Squamous Cell Carcinoma** | Cancer in the lining of bronchial tubes |
| 🔵 **Large Cell Carcinoma** | Fast-growing lung cancer |

---

## ✨ Features

- 🧠 **DenseNet Architecture**: Transfer learning with DenseNet121/169/201
- 📊 **Beautiful Web UI**: Modern Gradio interface with dark theme
- 🔥 **GradCAM Visualization**: Understand model predictions
- ⚖️ **Class Imbalance Handling**: Weighted sampling and loss
- 📈 **Comprehensive Metrics**: Confusion matrix, ROC curves, F1-scores
- 💾 **Model Checkpointing**: Save and resume training
- 📱 **Responsive Design**: Works on desktop and mobile

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended)

### Setup

```bash
# Clone or navigate to project
cd LUNG-CANCER-PROJECT

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 📁 Dataset Structure

Organize your data as follows:

```
data/
├── train/
│   ├── normal/           # Normal lung tissue images
│   ├── benign/           # Benign tumor images
│   ├── malignant/        # Malignant tumor images
│   ├── adenocarcinoma/   # Adenocarcinoma images
│   ├── squamous_cell/    # Squamous cell carcinoma images
│   └── large_cell/       # Large cell carcinoma images
├── val/
│   └── (same structure)
└── test/
    └── (same structure)
```

### Create Directory Structure

```bash
python train_model.py --setup
```

---

## 🎓 Training

### Basic Training

```bash
python train_model.py
```

### Advanced Options

```bash
# Train with custom settings
python train_model.py \
    --model densenet169 \
    --epochs 100 \
    --batch_size 32 \
    --learning_rate 0.0001 \
    --experiment_name my_experiment

# Resume training from checkpoint
python train_model.py --resume models/checkpoint_epoch_10.pth

# Quick test run
python train_model.py --dry_run
```

### Monitor Training

```bash
tensorboard --logdir logs/
```

---

## 🔮 Inference

### Command Line

```bash
# Single image
python inference.py --image path/to/lung_xray.jpg

# With GradCAM visualization
python inference.py --image path/to/image.png --gradcam --show

# Batch prediction
python inference.py --image path/to/image_folder/
```

### Python API

```python
from src.predict import Predictor

# Load model
predictor = Predictor(checkpoint_path="models/best_model.pth")

# Predict
result = predictor.predict("lung_scan.jpg")
print(f"Prediction: {result['predicted_class']}")
print(f"Confidence: {result['confidence']*100:.2f}%")

# With GradCAM
prediction, heatmap = predictor.predict_with_gradcam("lung_scan.jpg")
```

---

## 🌐 Web Interface

Launch the beautiful Gradio web interface:

```bash
python app.py
```

Then open <http://localhost:7860> in your browser.

### Features

- 📤 Drag-and-drop image upload
- 🔥 Real-time GradCAM visualization
- 📊 Interactive probability charts
- 📱 Mobile-responsive design

---

## 📊 Model Evaluation

```python
from src.model import create_model
from src.dataset import get_data_loaders
from src.evaluate import evaluate_model

# Load model and data
model = create_model(checkpoint_path="models/best_model.pth")
_, _, test_loader = get_data_loaders()

# Generate evaluation report
metrics = evaluate_model(model, test_loader, save_dir="evaluation_results/")
```

---

## 🏗️ Project Structure

```
LUNG-CANCER-PROJECT/
├── src/
│   ├── __init__.py
│   ├── config.py          # Configuration settings
│   ├── dataset.py         # Dataset and data loading
│   ├── model.py           # DenseNet model architecture
│   ├── train.py           # Training pipeline
│   ├── evaluate.py        # Evaluation metrics
│   ├── predict.py         # Inference module
│   └── utils.py           # Utility functions
├── data/                   # Dataset directory
├── models/                 # Saved model checkpoints
├── logs/                   # TensorBoard logs
├── train_model.py          # Training script
├── inference.py            # CLI inference script
├── app.py                  # Gradio web interface
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

---

## ⚙️ Configuration

Edit `src/config.py` to customize:

```python
# Model settings
MODEL_CONFIG = {
    "model_name": "densenet121",  # or densenet169, densenet201
    "pretrained": True,
    "freeze_backbone": False,
    "dropout_rate": 0.5,
}

# Training settings
TRAIN_CONFIG = {
    "batch_size": 16,
    "num_epochs": 50,
    "learning_rate": 1e-4,
    "early_stopping_patience": 10,
}
```

---

## 📈 Results

After training, you'll find:

- **Best Model**: `models/best_model.pth`
- **Training Logs**: `logs/[experiment_name]/`
- **Evaluation Results**: Confusion matrix, ROC curves, metrics

---

## ⚠️ Disclaimer

> **This tool is for research and educational purposes only.**
>
> It should NOT be used as a substitute for professional medical diagnosis.
> Always consult qualified healthcare professionals for medical decisions.

---

## 📝 License

MIT License - feel free to use for research and educational purposes.

---

<div align="center">

**Made with ❤️ using PyTorch & Gradio**

</div>
