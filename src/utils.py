"""
Utility functions for Lung Cancer Classification project.
"""
import os
import random
import shutil
from pathlib import Path
from typing import Tuple, List, Optional
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from .config import CLASS_FOLDERS, DATA_DIR


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    

def create_data_directories(base_dir: Path = None):
    """
    Create the required directory structure for the dataset.
    
    Args:
        base_dir: Base data directory
    """
    if base_dir is None:
        base_dir = DATA_DIR
    else:
        base_dir = Path(base_dir)
        
    for split in ['train', 'val', 'test']:
        for class_folder in CLASS_FOLDERS:
            dir_path = base_dir / split / class_folder
            dir_path.mkdir(parents=True, exist_ok=True)
            
    print(f"✅ Created data directories at {base_dir}")
    print("\nDirectory structure:")
    print("data/")
    for split in ['train', 'val', 'test']:
        print(f"  └── {split}/")
        for class_folder in CLASS_FOLDERS:
            print(f"      └── {class_folder}/")


def split_dataset(
    source_dir: Path,
    dest_dir: Path = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
):
    """
    Split a flat dataset into train/val/test sets.
    
    Args:
        source_dir: Source directory with class folders
        dest_dir: Destination directory
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
        seed: Random seed
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    if dest_dir is None:
        dest_dir = DATA_DIR
        
    source_dir = Path(source_dir)
    dest_dir = Path(dest_dir)
    
    random.seed(seed)
    
    # Create directories
    create_data_directories(dest_dir)
    
    # Process each class
    for class_folder in CLASS_FOLDERS:
        class_path = source_dir / class_folder
        
        if not class_path.exists():
            print(f"Warning: {class_path} not found, skipping...")
            continue
            
        # Get all images
        images = list(class_path.glob("*.*"))
        images = [f for f in images if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}]
        
        if not images:
            print(f"Warning: No images found in {class_path}")
            continue
            
        # Shuffle and split
        random.shuffle(images)
        n = len(images)
        
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        train_images = images[:train_end]
        val_images = images[train_end:val_end]
        test_images = images[val_end:]
        
        # Copy files
        for split, split_images in [('train', train_images), 
                                     ('val', val_images), 
                                     ('test', test_images)]:
            dest = dest_dir / split / class_folder
            for img in split_images:
                shutil.copy2(img, dest / img.name)
                
        print(f"✅ {class_folder}: {len(train_images)} train, "
              f"{len(val_images)} val, {len(test_images)} test")
              
    print(f"\n✅ Dataset split complete! Data saved to {dest_dir}")


def get_dataset_stats(data_dir: Path = None) -> dict:
    """
    Get statistics about the dataset.
    
    Args:
        data_dir: Data directory path
        
    Returns:
        Dictionary with dataset statistics
    """
    if data_dir is None:
        data_dir = DATA_DIR
    else:
        data_dir = Path(data_dir)
        
    stats = {'total': 0}
    
    for split in ['train', 'val', 'test']:
        split_path = data_dir / split
        if not split_path.exists():
            continue
            
        stats[split] = {}
        split_total = 0
        
        for class_folder in CLASS_FOLDERS:
            class_path = split_path / class_folder
            if class_path.exists():
                count = len(list(class_path.glob("*.*")))
                stats[split][class_folder] = count
                split_total += count
                
        stats[split]['total'] = split_total
        stats['total'] += split_total
        
    return stats


def print_dataset_stats(data_dir: Path = None):
    """Print formatted dataset statistics."""
    stats = get_dataset_stats(data_dir)
    
    print("\n📊 Dataset Statistics")
    print("=" * 60)
    print(f"Total images: {stats['total']}")
    print("-" * 60)
    
    for split in ['train', 'val', 'test']:
        if split in stats:
            print(f"\n{split.upper()}:")
            for class_folder in CLASS_FOLDERS:
                if class_folder in stats[split]:
                    print(f"  {class_folder}: {stats[split][class_folder]}")
            print(f"  Total: {stats[split]['total']}")


def plot_training_history(
    history: dict,
    save_path: str = None
) -> plt.Figure:
    """
    Plot training history curves.
    
    Args:
        history: Training history dictionary
        save_path: Path to save the figure
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss', color='#3498db', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', color='#e74c3c', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss', fontsize=11)
    axes[0].set_title('Training & Validation Loss', fontsize=13, fontweight='bold')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Train Acc', color='#3498db', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Acc', color='#e74c3c', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Accuracy (%)', fontsize=11)
    axes[1].set_title('Training & Validation Accuracy', fontsize=13, fontweight='bold')
    axes[1].legend(loc='lower right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training history plot to {save_path}")
        
    return fig


def denormalize_image(
    tensor: torch.Tensor,
    mean: List[float] = [0.485, 0.456, 0.406],
    std: List[float] = [0.229, 0.224, 0.225]
) -> np.ndarray:
    """
    Denormalize an image tensor.
    
    Args:
        tensor: Normalized image tensor
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Denormalized numpy array
    """
    tensor = tensor.clone()
    
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
        
    tensor = tensor.clamp(0, 1)
    return tensor.permute(1, 2, 0).numpy()


def visualize_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    predictions: torch.Tensor = None,
    n_samples: int = 8
) -> plt.Figure:
    """
    Visualize a batch of images with labels.
    
    Args:
        images: Batch of image tensors
        labels: True labels
        predictions: Predicted labels (optional)
        n_samples: Number of samples to show
        
    Returns:
        Matplotlib figure
    """
    from .config import CLASS_NAMES
    
    n_samples = min(n_samples, len(images))
    n_cols = 4
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3*n_cols, 3*n_rows))
    axes = axes.flatten() if n_samples > 1 else [axes]
    
    for idx in range(n_samples):
        img = denormalize_image(images[idx].cpu())
        label = CLASS_NAMES[labels[idx].item()]
        
        axes[idx].imshow(img)
        
        if predictions is not None:
            pred = CLASS_NAMES[predictions[idx].item()]
            color = 'green' if pred == label else 'red'
            axes[idx].set_title(f"True: {label}\nPred: {pred}", fontsize=8, color=color)
        else:
            axes[idx].set_title(label, fontsize=9)
            
        axes[idx].axis('off')
        
    # Hide empty subplots
    for idx in range(n_samples, len(axes)):
        axes[idx].axis('off')
        
    plt.tight_layout()
    return fig
