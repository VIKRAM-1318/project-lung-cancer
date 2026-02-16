"""
Dataset handling for Lung Cancer Classification.
Configured for user's specific dataset structure.
"""
import os
from pathlib import Path
from typing import Tuple, Optional, List
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import numpy as np
from collections import Counter

from .config import (
    DATA_DIR, CLASS_NAMES, NUM_CLASSES,
    DATA_CONFIG, AUGMENTATION_CONFIG,
    get_class_folders
)


class LungCancerDataset(Dataset):
    """
    Custom dataset for lung cancer classification.
    Supports the user's specific dataset structure.
    """
    
    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        transform: Optional[transforms.Compose] = None
    ):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Path to the data directory
            split: Dataset split (train, valid, test)
            transform: Torchvision transforms to apply
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.samples = []
        self.labels = []
        
        # Get correct folder names based on split
        self.class_folders = get_class_folders(split)
        
        # Load all image paths and labels
        self._load_samples()
        
    def _load_samples(self):
        """Load all image samples from the data directory."""
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.dcm'}
        
        # Map split name: valid -> valid (in data folder it's 'valid')
        split_dir = self.data_dir / self.split
        
        if not split_dir.exists():
            print(f"Warning: Split directory '{split_dir}' not found")
            return
        
        for class_idx, class_folder in enumerate(self.class_folders):
            class_path = split_dir / class_folder
            
            if not class_path.exists():
                print(f"Warning: Class folder '{class_folder}' not found at {class_path}")
                continue
            
            count = 0
            for img_path in class_path.iterdir():
                if img_path.suffix.lower() in valid_extensions:
                    self.samples.append(str(img_path))
                    self.labels.append(class_idx)
                    count += 1
            
            print(f"  Loaded {count} images from {class_folder}")
        
        print(f"Total {self.split} samples: {len(self.samples)}")
            
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (image tensor, label)
        """
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(img_path).convert("RGB")
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
            
        return image, label
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Calculate class weights for handling imbalanced datasets.
        
        Returns:
            Tensor of class weights
        """
        class_counts = Counter(self.labels)
        total_samples = len(self.labels)
        
        weights = []
        for i in range(NUM_CLASSES):
            count = class_counts.get(i, 1)  # Avoid division by zero
            weights.append(total_samples / (NUM_CLASSES * count))
            
        return torch.FloatTensor(weights)
    
    def get_sample_weights(self) -> List[float]:
        """
        Calculate per-sample weights for weighted sampling.
        
        Returns:
            List of sample weights
        """
        class_weights = self.get_class_weights()
        return [class_weights[label].item() for label in self.labels]


def get_train_transforms() -> transforms.Compose:
    """Get data augmentation transforms for training."""
    transform_list = [
        transforms.Resize((DATA_CONFIG["image_size"], DATA_CONFIG["image_size"])),
    ]
    
    # Random cropping
    if AUGMENTATION_CONFIG["random_crop"]:
        transform_list.append(
            transforms.RandomResizedCrop(
                DATA_CONFIG["image_size"],
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1)
            )
        )
    
    # Horizontal flip
    if AUGMENTATION_CONFIG["horizontal_flip"]:
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
    
    # Vertical flip
    if AUGMENTATION_CONFIG["vertical_flip"]:
        transform_list.append(transforms.RandomVerticalFlip(p=0.5))
    
    # Rotation
    if AUGMENTATION_CONFIG["rotation_degrees"] > 0:
        transform_list.append(
            transforms.RandomRotation(AUGMENTATION_CONFIG["rotation_degrees"])
        )
    
    # Color jitter
    transform_list.append(
        transforms.ColorJitter(
            brightness=AUGMENTATION_CONFIG["brightness"],
            contrast=AUGMENTATION_CONFIG["contrast"],
            saturation=AUGMENTATION_CONFIG["saturation"]
        )
    )
    
    # Gaussian blur
    if AUGMENTATION_CONFIG["gaussian_blur"]:
        transform_list.append(
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
            ], p=0.3)
        )
    
    # Convert to tensor and normalize
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=DATA_CONFIG["mean"], std=DATA_CONFIG["std"])
    ])
    
    return transforms.Compose(transform_list)


def get_val_transforms() -> transforms.Compose:
    """Get transforms for validation/testing (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((DATA_CONFIG["image_size"], DATA_CONFIG["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=DATA_CONFIG["mean"], std=DATA_CONFIG["std"])
    ])


def get_data_loaders(
    data_dir: Optional[Path] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    use_weighted_sampling: bool = True
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        data_dir: Base data directory
        batch_size: Batch size for data loading
        num_workers: Number of worker processes
        use_weighted_sampling: Whether to use weighted sampling for imbalanced data
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    if data_dir is None:
        data_dir = DATA_DIR
    else:
        data_dir = Path(data_dir)
        
    if batch_size is None:
        batch_size = DATA_CONFIG.get("batch_size", 16)
        
    if num_workers is None:
        num_workers = DATA_CONFIG.get("num_workers", 4)
    
    print("\n📂 Loading dataset from:", data_dir)
    print("-" * 50)
    
    # Create datasets
    print("\n📁 Loading TRAIN set:")
    train_dataset = LungCancerDataset(
        data_dir,
        split="train",
        transform=get_train_transforms()
    )
    
    print("\n📁 Loading VALIDATION set:")
    val_dataset = LungCancerDataset(
        data_dir,
        split="valid",  # User's folder is named 'valid'
        transform=get_val_transforms()
    )
    
    print("\n📁 Loading TEST set:")
    test_dataset = LungCancerDataset(
        data_dir,
        split="test",
        transform=get_val_transforms()
    )
    
    print("-" * 50)
    
    # Create samplers for handling class imbalance
    train_sampler = None
    shuffle_train = True
    
    if use_weighted_sampling and len(train_dataset) > 0:
        sample_weights = train_dataset.get_sample_weights()
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_dataset),
            replacement=True
        )
        shuffle_train = False  # Sampler handles shuffling
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def get_single_image_transform() -> transforms.Compose:
    """Get transforms for single image inference."""
    return get_val_transforms()
