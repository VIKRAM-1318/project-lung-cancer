"""
Training pipeline for Lung Cancer Classification model.
Includes learning rate scheduling, early stopping, and checkpointing.
"""
import os
import time
from pathlib import Path
from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

from .config import (
    TRAIN_CONFIG, DEVICE, CLASS_NAMES,
    get_model_path, get_log_dir
)
from .model import LungCancerDenseNet, count_parameters
from .dataset import get_data_loaders


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            
        Returns:
            True if training should stop
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
            
        return self.early_stop


class Trainer:
    """Training manager for the lung cancer classification model."""
    
    def __init__(
        self,
        model: LungCancerDenseNet,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module = None,
        optimizer: optim.Optimizer = None,
        scheduler = None,
        experiment_name: str = "lung_cancer_densenet",
        class_weights: torch.Tensor = None
    ):
        """
        Initialize the trainer.
        
        Args:
            model: The DenseNet model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            experiment_name: Name for logging
            class_weights: Class weights for imbalanced data
        """
        self.model = model.to(DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.experiment_name = experiment_name
        
        # Set up loss function with class weights
        if criterion is None:
            if class_weights is not None:
                class_weights = class_weights.to(DEVICE)
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.criterion = criterion
            
        # Set up optimizer
        if optimizer is None:
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=TRAIN_CONFIG["learning_rate"],
                weight_decay=TRAIN_CONFIG["weight_decay"]
            )
        else:
            self.optimizer = optimizer
            
        # Set up scheduler
        if scheduler is None:
            self.scheduler = self._get_scheduler()
        else:
            self.scheduler = scheduler
            
        # Training state
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.best_val_loss = float('inf')
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=TRAIN_CONFIG["early_stopping_patience"]
        )
        
        # TensorBoard writer
        self.writer = SummaryWriter(get_log_dir(experiment_name))
        
        # Log model info
        total_params, trainable_params = count_parameters(model)
        print(f"Model: {model.model_name}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
    def _get_scheduler(self):
        """Get the learning rate scheduler based on config."""
        scheduler_name = TRAIN_CONFIG["scheduler"]
        
        if scheduler_name == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer, step_size=10, gamma=0.1
            )
        elif scheduler_name == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=TRAIN_CONFIG["num_epochs"]
            )
        elif scheduler_name == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )
        else:
            return None
            
    def train_epoch(self) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })
            
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, float]:
        """
        Validate the model.
        
        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in self.val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        val_loss = running_loss / len(self.val_loader)
        val_acc = 100. * correct / total
        
        return val_loss, val_acc
    
    def save_checkpoint(self, filename: str = None, is_best: bool = False):
        """Save model checkpoint."""
        if filename is None:
            filename = f"checkpoint_epoch_{self.current_epoch}.pth"
            
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
            'history': self.history,
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
            
        save_path = get_model_path(filename.replace('.pth', ''))
        torch.save(checkpoint, save_path)
        
        if is_best:
            best_path = get_model_path("best_model")
            torch.save(checkpoint, best_path)
            print(f"💾 Saved best model with validation accuracy: {self.best_val_acc:.2f}%")
            
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_acc = checkpoint['best_val_acc']
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
        
    def train(self, num_epochs: int = None) -> Dict:
        """
        Full training loop.
        
        Args:
            num_epochs: Number of epochs to train
            
        Returns:
            Training history dictionary
        """
        if num_epochs is None:
            num_epochs = TRAIN_CONFIG["num_epochs"]
            
        start_epoch = self.current_epoch
        print(f"\n🚀 Starting training for {num_epochs} epochs...")
        print(f"📊 Training samples: {len(self.train_loader.dataset)}")
        print(f"📊 Validation samples: {len(self.val_loader.dataset)}")
        print(f"🖥️  Device: {DEVICE}")
        print("-" * 60)
        
        for epoch in range(start_epoch, start_epoch + num_epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            # Training phase
            train_loss, train_acc = self.train_epoch()
            
            # Validation phase
            val_loss, val_acc = self.validate()
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Log to TensorBoard
            self.writer.add_scalars('Loss', {
                'train': train_loss, 'val': val_loss
            }, epoch)
            self.writer.add_scalars('Accuracy', {
                'train': train_acc, 'val': val_acc
            }, epoch)
            self.writer.add_scalar('Learning Rate',
                self.optimizer.param_groups[0]['lr'], epoch)
            
            # Update scheduler
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
                    
            # Check for best model
            is_best = False
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_val_loss = val_loss
                is_best = True
                
            # Save checkpoints
            if is_best or (epoch + 1) % TRAIN_CONFIG["save_frequency"] == 0:
                self.save_checkpoint(is_best=is_best)
                
            # Print epoch summary
            epoch_time = time.time() - epoch_start
            print(f"Epoch {epoch + 1}/{start_epoch + num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                  f"Time: {epoch_time:.1f}s")
            
            # Early stopping check
            if self.early_stopping(val_loss):
                print(f"\n⚠️  Early stopping triggered at epoch {epoch + 1}")
                break
                
        print("-" * 60)
        print(f"✅ Training completed! Best validation accuracy: {self.best_val_acc:.2f}%")
        
        self.writer.close()
        return self.history


def train_model(
    data_dir: str = None,
    model_name: str = None,
    num_epochs: int = None,
    batch_size: int = None,
    learning_rate: float = None,
    experiment_name: str = "lung_cancer_densenet",
    resume_from: str = None
) -> Tuple[LungCancerDenseNet, Dict]:
    """
    Main training function.
    
    Args:
        data_dir: Path to data directory
        model_name: DenseNet variant
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        experiment_name: Name for logging
        resume_from: Checkpoint path to resume from
        
    Returns:
        Tuple of (trained model, training history)
    """
    # Get data loaders
    train_loader, val_loader, _ = get_data_loaders(
        data_dir=data_dir,
        batch_size=batch_size or TRAIN_CONFIG["batch_size"]
    )
    
    # Get class weights from training dataset
    class_weights = train_loader.dataset.get_class_weights()
    
    # Create model
    model = LungCancerDenseNet(model_name=model_name)
    
    # Create optimizer with custom learning rate if provided
    optimizer = None
    if learning_rate:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=TRAIN_CONFIG["weight_decay"]
        )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        experiment_name=experiment_name,
        class_weights=class_weights
    )
    
    # Resume from checkpoint if specified
    if resume_from:
        trainer.load_checkpoint(resume_from)
        
    # Train
    history = trainer.train(num_epochs=num_epochs)
    
    return model, history
