"""
Configuration settings for Lung Cancer Classification model.
Configured for the user's specific dataset.
"""
import os
import torch
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent

# User's dataset path
DATA_DIR = Path(r"C:\Users\rv367\LungcancerDataSet\Data")

# Model and logs will be in project directory
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# Class names (display names)
CLASS_NAMES = [
    "Normal Lung Tissue",
    "Benign Lung Tumors",
    "Malignant Lung Tumors",
    "Lung Adenocarcinoma",
    "Squamous Cell Carcinoma",
    "Large Cell Carcinoma"
]

# Folder mappings for train/valid (they have the same structure)
TRAIN_VALID_FOLDERS = [
    "normal",
    "Bengin cases",
    "Malignant cases",
    "adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib",
    "squamous.cell.carcinoma_left.hilum_T1_N2_M0_IIIa",
    "large.cell.carcinoma_left.hilum_T2_N2_M0_IIIa"
]

# Folder mappings for test (slightly different naming)
TEST_FOLDERS = [
    "normal",
    "BenginCases",
    "MalignantCases",
    "adenocarcinoma",
    "squamous.cell.carcinoma",
    "large.cell.carcinoma"
]

# Default CLASS_FOLDERS for backward compatibility (uses train/valid structure)
CLASS_FOLDERS = TRAIN_VALID_FOLDERS

NUM_CLASSES = len(CLASS_NAMES)

# Model configuration - DenseNet ONLY
MODEL_CONFIG = {
    "model_name": "densenet121",  # Options: densenet121, densenet169, densenet201
    "pretrained": True,
    "freeze_backbone": False,
    "dropout_rate": 0.5,
}

# Training configuration
TRAIN_CONFIG = {
    "batch_size": 16,
    "num_epochs": 50,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "scheduler": "cosine",  # Options: step, cosine, plateau
    "early_stopping_patience": 10,
    "save_frequency": 5,
}

# Data configuration
DATA_CONFIG = {
    "image_size": 224,
    "mean": [0.485, 0.456, 0.406],  # ImageNet normalization
    "std": [0.229, 0.224, 0.225],
    "num_workers": 4,
}

# Augmentation settings
AUGMENTATION_CONFIG = {
    "horizontal_flip": True,
    "vertical_flip": False,
    "rotation_degrees": 15,
    "brightness": 0.2,
    "contrast": 0.2,
    "saturation": 0.2,
    "random_crop": True,
    "gaussian_blur": True,
}

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Visualization colors for each class
CLASS_COLORS = [
    "#4CAF50",  # Normal - Green
    "#FFC107",  # Benign - Amber
    "#FF5722",  # Malignant - Deep Orange
    "#E91E63",  # Adenocarcinoma - Pink
    "#9C27B0",  # Squamous Cell - Purple
    "#3F51B5",  # Large Cell - Indigo
]

def get_model_path(model_name: str = "best_model") -> Path:
    """Get path for saving/loading model."""
    return MODELS_DIR / f"{model_name}.pth"

def get_log_dir(experiment_name: str = "default") -> Path:
    """Get directory for tensorboard logs."""
    log_dir = LOGS_DIR / experiment_name
    log_dir.mkdir(exist_ok=True)
    return log_dir

def get_class_folders(split: str = "train"):
    """Get the appropriate folder names based on split."""
    if split == "test":
        return TEST_FOLDERS
    else:
        return TRAIN_VALID_FOLDERS
