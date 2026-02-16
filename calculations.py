"""
Comprehensive Calculations for Lung Cancer Classification Project.
Includes: Model Performance, Training Statistics, Medical Metrics, and Dataset Statistics.
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
from collections import Counter
import json
from datetime import datetime
from PIL import Image
import os

from src.config import (
    CLASS_NAMES, NUM_CLASSES, DATA_DIR, MODELS_DIR, DEVICE,
    TRAIN_CONFIG, DATA_CONFIG, MODEL_CONFIG,
    get_class_folders
)


def print_header(title: str):
    """Print a formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_subheader(title: str):
    """Print a formatted subsection header."""
    print(f"\n--- {title} ---")


# =============================================================================
# 1. DATASET STATISTICS
# =============================================================================

def calculate_dataset_statistics():
    """Calculate and display dataset statistics."""
    print_header("📊 DATASET STATISTICS")
    
    splits = ["train", "valid", "test"]
    total_images = 0
    all_stats = {}
    
    for split in splits:
        split_dir = DATA_DIR / split
        if not split_dir.exists():
            print(f"⚠️  {split} directory not found at {split_dir}")
            continue
        
        print_subheader(f"{split.upper()} Set")
        
        class_folders = get_class_folders(split)
        split_stats = {}
        split_total = 0
        
        for i, (class_name, folder_name) in enumerate(zip(CLASS_NAMES, class_folders)):
            folder_path = split_dir / folder_name
            if folder_path.exists():
                # Count images
                image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
                images = [f for f in folder_path.iterdir() 
                         if f.suffix.lower() in image_extensions]
                count = len(images)
                
                # Get image size info (sample first image)
                size_info = "N/A"
                if images:
                    try:
                        with Image.open(images[0]) as img:
                            size_info = f"{img.size[0]}x{img.size[1]}"
                    except:
                        pass
                
                split_stats[class_name] = count
                split_total += count
                print(f"  {class_name:30s}: {count:5d} images  (Sample size: {size_info})")
            else:
                split_stats[class_name] = 0
                print(f"  {class_name:30s}: ⚠️ Folder not found")
        
        all_stats[split] = split_stats
        total_images += split_total
        
        # Class distribution percentages
        print(f"\n  📈 Class Distribution for {split}:")
        for class_name, count in split_stats.items():
            if split_total > 0:
                percentage = (count / split_total) * 100
                bar = "█" * int(percentage / 2)
                print(f"    {class_name:30s}: {percentage:5.1f}% {bar}")
        
        print(f"\n  Total {split} images: {split_total}")
    
    print_subheader("OVERALL SUMMARY")
    print(f"  Total images in dataset: {total_images}")
    print(f"  Number of classes: {NUM_CLASSES}")
    
    return all_stats


# =============================================================================
# 2. MODEL PERFORMANCE CALCULATIONS
# =============================================================================

def load_checkpoint_metrics(checkpoint_path: Path):
    """Load metrics from a checkpoint file."""
    if not checkpoint_path.exists():
        return None
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        return checkpoint
    except Exception as e:
        print(f"  Error loading {checkpoint_path.name}: {e}")
        return None


def calculate_model_performance():
    """Calculate and display model performance metrics."""
    print_header("🎯 MODEL PERFORMANCE METRICS")
    
    # Load best model checkpoint
    best_model_path = MODELS_DIR / "best_model.pth"
    checkpoint = load_checkpoint_metrics(best_model_path)
    
    if checkpoint is None:
        print("  ⚠️  No trained model checkpoint found.")
        print("  Train a model first using: python train_model.py")
        return None
    
    print_subheader("Best Model Checkpoint Info")
    
    # Extract metrics from checkpoint
    epoch = checkpoint.get('epoch', 'Unknown')
    best_val_acc = checkpoint.get('best_val_acc', checkpoint.get('val_acc', 'Unknown'))
    train_loss = checkpoint.get('train_loss', 'Unknown')
    val_loss = checkpoint.get('val_loss', 'Unknown')
    
    print(f"  📌 Checkpoint Epoch: {epoch}")
    
    if isinstance(best_val_acc, (int, float)):
        print(f"  🏆 Best Validation Accuracy: {best_val_acc * 100:.2f}%")
    
    if isinstance(train_loss, (int, float)):
        print(f"  📉 Training Loss: {train_loss:.4f}")
    
    if isinstance(val_loss, (int, float)):
        print(f"  📉 Validation Loss: {val_loss:.4f}")
    
    # Calculate model size
    model_size_mb = best_model_path.stat().st_size / (1024 * 1024)
    print(f"  💾 Model Size: {model_size_mb:.2f} MB")
    
    # Count parameters
    if 'model_state_dict' in checkpoint:
        total_params = sum(p.numel() for p in checkpoint['model_state_dict'].values())
        trainable_params = total_params  # Approximation
        print(f"  🔢 Total Parameters: {total_params:,}")
        print(f"  🔢 Trainable Parameters: ~{trainable_params:,}")
    
    return checkpoint


def calculate_medical_metrics(confusion_matrix: np.ndarray = None):
    """
    Calculate core medical classification metrics.
    Focuses on 4 essential metrics: Accuracy, Sensitivity, Specificity, and F1 Score.
    
    If no confusion matrix provided, displays detailed formulas and explanations.
    """
    print_header("🏥 CORE MEDICAL CLASSIFICATION METRICS")
    
    if confusion_matrix is None:
        print("  ℹ️  No confusion matrix available from evaluation.")
        print("  Showing detailed metric formulas and explanations:\n")
        
        print_subheader("📐 MATHEMATICAL FORMULATIONS")
        print("""
  ╔═══════════════════════════════════════════════════════════════════╗
  ║                    CORE EVALUATION METRICS                        ║
  ╚═══════════════════════════════════════════════════════════════════╝
  
  For Multi-Class Classification (6 classes in this project):
  
  ┌─────────────────────────────────────────────────────────────────┐
  │ 1. ACCURACY - Overall Correctness                              │
  └─────────────────────────────────────────────────────────────────┘
  
     Formula:
     ┌─────────────────────────────────────────────────────┐
     │  Accuracy = (Total Correct Predictions) / (Total)   │
     │           = (TP₁ + TP₂ + ... + TP₆) / N            │
     └─────────────────────────────────────────────────────┘
     
     where:
     • TPᵢ = True Positives for class i (diagonal in confusion matrix)
     • N   = Total number of samples
     
     Interpretation:
     • Percentage of all predictions that are correct
     • Range: [0, 1] or [0%, 100%]
     • Higher is better
  
  ┌─────────────────────────────────────────────────────────────────┐
  │ 2. SENSITIVITY (Recall / True Positive Rate) - Per Class       │
  └─────────────────────────────────────────────────────────────────┘
  
     Formula:
     ┌─────────────────────────────────────────────────────┐
     │  Sensitivityᵢ = TPᵢ / (TPᵢ + FNᵢ)                  │
     └─────────────────────────────────────────────────────┘
     
     where:
     • TPᵢ = True Positives for class i
     • FNᵢ = False Negatives for class i (missed detections)
     
     Macro-Average:
     ┌─────────────────────────────────────────────────────┐
     │  Sensitivity_avg = Σ(Sensitivityᵢ) / 6             │
     └─────────────────────────────────────────────────────┘
     
     Interpretation:
     • Ability to correctly identify positive cases
     • CRITICAL for cancer detection (minimize false negatives)
     • Range: [0, 1] or [0%, 100%]
     • Higher is better
  
  ┌─────────────────────────────────────────────────────────────────┐
  │ 3. SPECIFICITY (True Negative Rate) - Per Class                │
  └─────────────────────────────────────────────────────────────────┘
  
     Formula:
     ┌─────────────────────────────────────────────────────┐
     │  Specificityᵢ = TNᵢ / (TNᵢ + FPᵢ)                  │
     └─────────────────────────────────────────────────────┘
     
     where:
     • TNᵢ = True Negatives for class i
     • FPᵢ = False Positives for class i (false alarms)
     
     For multi-class classification:
     • TNᵢ = Total_samples - (TPᵢ + FPᵢ + FNᵢ)
     • FPᵢ = Sum of column i (excluding diagonal)
     
     Macro-Average:
     ┌─────────────────────────────────────────────────────┐
     │  Specificity_avg = Σ(Specificityᵢ) / 6             │
     └─────────────────────────────────────────────────────┘
     
     Interpretation:
     • Ability to correctly identify negative cases
     • Important to avoid unnecessary treatments
     • Range: [0, 1] or [0%, 100%]
     • Higher is better
  
  ┌─────────────────────────────────────────────────────────────────┐
  │ 4. F1 SCORE - Harmonic Mean of Precision and Recall            │
  └─────────────────────────────────────────────────────────────────┘
  
     Formula:
     ┌─────────────────────────────────────────────────────┐
     │  Precisionᵢ = TPᵢ / (TPᵢ + FPᵢ)                    │
     │                                                     │
     │  F1_Scoreᵢ = 2 × (Precisionᵢ × Sensitivityᵢ)      │
     │              ─────────────────────────────────      │
     │              (Precisionᵢ + Sensitivityᵢ)           │
     └─────────────────────────────────────────────────────┘
     
     Macro-Average:
     ┌─────────────────────────────────────────────────────┐
     │  F1_avg = Σ(F1_Scoreᵢ) / 6                         │
     └─────────────────────────────────────────────────────┘
     
     Interpretation:
     • Balanced measure of precision and recall
     • Useful when you need balance between false positives and false negatives
     • Range: [0, 1] or [0%, 100%]
     • Higher is better
  
  ╔═══════════════════════════════════════════════════════════════════╗
  ║              CONFUSION MATRIX COMPONENTS                          ║
  ╚═══════════════════════════════════════════════════════════════════╝
  
  For each class i:
  
  • TP (True Positive):  Correctly predicted as class i
                        → confusion_matrix[i][i]
  
  • FN (False Negative): Actually class i, predicted as other
                        → sum(row i) - TP
  
  • FP (False Positive): Other classes predicted as class i
                        → sum(column i) - TP
  
  • TN (True Negative):  Correctly predicted as NOT class i
                        → total - (TP + FN + FP)
""")
        
        print_subheader("📊 CLINICAL SIGNIFICANCE")
        print("""
  Medical Context for Lung Cancer Classification:
  
  • SENSITIVITY (Recall):
    → High sensitivity is CRITICAL for cancer detection
    → Minimizes missed cancer cases (false negatives)
    → Target: >90% for cancer screening systems
  
  • SPECIFICITY:
    → Reduces false alarms and unnecessary procedures
    → Important for patient well-being and healthcare costs
    → Target: >85% to minimize false positives
  
  • F1 SCORE:
    → Balances sensitivity and precision
    → Useful for overall model quality assessment
    → Target: >85% for reliable clinical support
  
  • ACCURACY:
    → Overall system performance
    → Can be misleading with imbalanced datasets
    → Should be evaluated alongside other metrics
""")
        return
    
    # If confusion matrix is provided, calculate actual metrics
    print_subheader("Per-Class Core Metrics")
    
    # Calculate overall accuracy first
    total_correct = np.trace(confusion_matrix)
    total_samples = confusion_matrix.sum()
    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0
    
    print(f"\n  {'='*65}")
    print(f"  {'OVERALL ACCURACY':^65}")
    print(f"  {'='*65}")
    print(f"  {overall_accuracy * 100:.2f}% ({total_correct}/{total_samples} correct predictions)")
    print(f"  {'='*65}\n")
    
    # Per-class metrics
    sensitivities = []
    specificities = []
    f1_scores = []
    
    print(f"  {'Class':<30} | {'Sensitivity':<12} | {'Specificity':<12} | {'F1 Score':<12}")
    print(f"  {'-'*30}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}")
    
    for i, class_name in enumerate(CLASS_NAMES):
        # Calculate confusion matrix components
        tp = confusion_matrix[i, i]
        fn = confusion_matrix[i, :].sum() - tp
        fp = confusion_matrix[:, i].sum() - tp
        tn = confusion_matrix.sum() - tp - fn - fp
        
        # Calculate core metrics
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
        
        sensitivities.append(sensitivity)
        specificities.append(specificity)
        f1_scores.append(f1)
        
        print(f"  {class_name:<30} | {sensitivity*100:>10.2f}% | {specificity*100:>10.2f}% | {f1*100:>10.2f}%")
    
    # Macro averages
    print(f"  {'-'*30}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}")
    print(f"  {'MACRO AVERAGE':<30} | {np.mean(sensitivities)*100:>10.2f}% | {np.mean(specificities)*100:>10.2f}% | {np.mean(f1_scores)*100:>10.2f}%")
    print(f"  {'='*65}\n")


# =============================================================================
# 3. TRAINING STATISTICS
# =============================================================================

def calculate_training_statistics():
    """Calculate and display training statistics from checkpoints."""
    print_header("📈 TRAINING STATISTICS")
    
    # Find all checkpoints
    checkpoint_files = sorted(MODELS_DIR.glob("checkpoint_epoch_*.pth"))
    
    if not checkpoint_files:
        print("  ⚠️  No training checkpoints found.")
        return
    
    print_subheader("Training Progress by Epoch")
    
    epochs_data = []
    
    for cp_file in checkpoint_files:
        checkpoint = load_checkpoint_metrics(cp_file)
        if checkpoint:
            epoch = checkpoint.get('epoch', -1)
            train_loss = checkpoint.get('train_loss', None)
            val_loss = checkpoint.get('val_loss', None)
            val_acc = checkpoint.get('val_acc', None)
            lr = checkpoint.get('learning_rate', checkpoint.get('lr', None))
            
            epoch_data = {'epoch': epoch}
            if train_loss: epoch_data['train_loss'] = train_loss
            if val_loss: epoch_data['val_loss'] = val_loss
            if val_acc: epoch_data['val_acc'] = val_acc
            if lr: epoch_data['lr'] = lr
            
            epochs_data.append(epoch_data)
    
    # Sort by epoch
    epochs_data.sort(key=lambda x: x['epoch'])
    
    # Print table header
    print(f"\n  {'Epoch':>6} | {'Train Loss':>12} | {'Val Loss':>12} | {'Val Acc':>10} | {'LR':>12}")
    print("  " + "-" * 62)
    
    for data in epochs_data:
        epoch = data.get('epoch', 'N/A')
        train_loss = f"{data.get('train_loss', 'N/A'):.4f}" if 'train_loss' in data else 'N/A'
        val_loss = f"{data.get('val_loss', 'N/A'):.4f}" if 'val_loss' in data else 'N/A'
        val_acc = f"{data.get('val_acc', 0) * 100:.2f}%" if 'val_acc' in data else 'N/A'
        lr = f"{data.get('lr', 'N/A'):.2e}" if 'lr' in data else 'N/A'
        
        print(f"  {epoch:>6} | {train_loss:>12} | {val_loss:>12} | {val_acc:>10} | {lr:>12}")
    
    # Calculate training insights
    print_subheader("Training Insights")
    
    if epochs_data:
        best_epoch = max(epochs_data, key=lambda x: x.get('val_acc', 0))
        print(f"  🏆 Best Epoch: {best_epoch.get('epoch', 'N/A')}")
        if 'val_acc' in best_epoch:
            print(f"     Validation Accuracy: {best_epoch['val_acc'] * 100:.2f}%")
        
        if len(epochs_data) > 1:
            first_loss = epochs_data[0].get('train_loss', 0)
            last_loss = epochs_data[-1].get('train_loss', 0)
            if first_loss and last_loss:
                improvement = ((first_loss - last_loss) / first_loss) * 100
                print(f"  📉 Training Loss Improvement: {improvement:.1f}%")
    
    return epochs_data


# =============================================================================
# 4. CONFIGURATION SUMMARY
# =============================================================================

def display_configuration():
    """Display current model and training configuration."""
    print_header("⚙️  CONFIGURATION SUMMARY")
    
    print_subheader("Model Configuration")
    for key, value in MODEL_CONFIG.items():
        print(f"  {key:25s}: {value}")
    
    print_subheader("Training Configuration")
    for key, value in TRAIN_CONFIG.items():
        print(f"  {key:25s}: {value}")
    
    print_subheader("Data Configuration")
    for key, value in DATA_CONFIG.items():
        print(f"  {key:25s}: {value}")
    
    print_subheader("System Information")
    print(f"  {'Device':25s}: {DEVICE}")
    print(f"  {'PyTorch Version':25s}: {torch.__version__}")
    print(f"  {'CUDA Available':25s}: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  {'CUDA Device':25s}: {torch.cuda.get_device_name(0)}")
        print(f"  {'CUDA Memory':25s}: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# =============================================================================
# 5. INFERENCE CALCULATIONS
# =============================================================================

def generate_visualizations():
    """Generate and save visualization charts."""
    import matplotlib.pyplot as plt
    
    print_header("📊 GENERATING VISUALIZATIONS")
    
    output_dir = Path("visualizations")
    output_dir.mkdir(exist_ok=True)
    
    # 1. Training Curves from Checkpoints
    print_subheader("Training Curves")
    
    checkpoint_files = sorted(MODELS_DIR.glob("checkpoint_epoch_*.pth"))
    
    if checkpoint_files:
        epochs = []
        train_losses = []
        val_losses = []
        val_accs = []
        
        for cp_file in checkpoint_files:
            try:
                checkpoint = torch.load(cp_file, map_location='cpu', weights_only=False)
                epoch = checkpoint.get('epoch', -1)
                if epoch >= 0:
                    epochs.append(epoch)
                    train_losses.append(checkpoint.get('train_loss', None))
                    val_losses.append(checkpoint.get('val_loss', None))
                    val_accs.append(checkpoint.get('val_acc', None))
            except:
                continue
        
        # Sort by epoch
        sorted_data = sorted(zip(epochs, train_losses, val_losses, val_accs))
        epochs = [x[0] for x in sorted_data]
        train_losses = [x[1] for x in sorted_data]
        val_losses = [x[2] for x in sorted_data]
        val_accs = [x[3] for x in sorted_data]
        
        # Filter None values
        valid_train = [(e, l) for e, l in zip(epochs, train_losses) if l is not None]
        valid_val = [(e, l) for e, l in zip(epochs, val_losses) if l is not None]
        valid_acc = [(e, a) for e, a in zip(epochs, val_accs) if a is not None]
        
        # Plot Loss Curves
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss plot
        ax1 = axes[0]
        if valid_train:
            ax1.plot([x[0] for x in valid_train], [x[1] for x in valid_train], 
                    'b-o', label='Training Loss', linewidth=2, markersize=8)
        if valid_val:
            ax1.plot([x[0] for x in valid_val], [x[1] for x in valid_val], 
                    'r-s', label='Validation Loss', linewidth=2, markersize=8)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('📉 Training & Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_facecolor('#f8f9fa')
        
        # Accuracy plot
        ax2 = axes[1]
        if valid_acc:
            acc_values = [x[1] * 100 for x in valid_acc]
            ax2.plot([x[0] for x in valid_acc], acc_values, 
                    'g-^', label='Validation Accuracy', linewidth=2, markersize=8, color='#28a745')
            ax2.fill_between([x[0] for x in valid_acc], acc_values, alpha=0.3, color='#28a745')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_title('📈 Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.set_facecolor('#f8f9fa')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✅ Saved: {output_dir / 'training_curves.png'}")
    else:
        print("  ⚠️  No checkpoint files found for training curves")
    
    # 2. Dataset Distribution
    print_subheader("Dataset Distribution")
    
    splits = ["train", "valid", "test"]
    class_counts = {split: [] for split in splits}
    
    for split in splits:
        split_dir = DATA_DIR / split
        if split_dir.exists():
            class_folders = get_class_folders(split)
            for folder_name in class_folders:
                folder_path = split_dir / folder_name
                if folder_path.exists():
                    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
                    count = len([f for f in folder_path.iterdir() if f.suffix.lower() in image_extensions])
                    class_counts[split].append(count)
                else:
                    class_counts[split].append(0)
    
    if any(sum(counts) > 0 for counts in class_counts.values()):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        
        colors = ['#4CAF50', '#FFC107', '#FF5722', '#E91E63', '#9C27B0', '#3F51B5']
        short_names = ['Normal', 'Benign', 'Malignant', 'Adeno', 'Squamous', 'Large Cell']
        
        for idx, (split, counts) in enumerate(class_counts.items()):
            ax = axes[idx]
            if sum(counts) > 0:
                wedges, texts, autotexts = ax.pie(counts, labels=short_names, autopct='%1.1f%%',
                                                   colors=colors, explode=[0.02]*6,
                                                   shadow=True, startangle=90)
                ax.set_title(f'{split.upper()} Set\n({sum(counts)} images)', 
                           fontsize=12, fontweight='bold')
            else:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=14)
                ax.set_title(f'{split.upper()} Set', fontsize=12, fontweight='bold')
        
        plt.suptitle('🗂️ Dataset Class Distribution', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(output_dir / 'dataset_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✅ Saved: {output_dir / 'dataset_distribution.png'}")
    else:
        print("  ⚠️  Dataset not found for distribution chart")
    
    # 3. Model Performance Summary
    print_subheader("Model Performance Summary")
    
    best_model_path = MODELS_DIR / "best_model.pth"
    if best_model_path.exists():
        checkpoint = torch.load(best_model_path, map_location='cpu', weights_only=False)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics = {
            'Best Val Accuracy': checkpoint.get('best_val_acc', checkpoint.get('val_acc', 0)) * 100,
            'Final Train Loss': checkpoint.get('train_loss', 0) * 10,  # scaled for visibility
            'Final Val Loss': checkpoint.get('val_loss', 0) * 10,
        }
        
        bars = ax.barh(list(metrics.keys()), list(metrics.values()), 
                       color=['#28a745', '#007bff', '#dc3545'], height=0.5)
        
        for bar, value in zip(bars, metrics.values()):
            ax.text(value + 1, bar.get_y() + bar.get_height()/2, 
                   f'{value:.2f}{"%" if "Acc" in list(metrics.keys())[list(metrics.values()).index(value)] else ""}',
                   va='center', fontsize=11, fontweight='bold')
        
        ax.set_xlabel('Value', fontsize=12)
        ax.set_title('🎯 Model Performance Summary', fontsize=14, fontweight='bold')
        ax.set_xlim(0, max(metrics.values()) * 1.2)
        ax.grid(axis='x', alpha=0.3)
        ax.set_facecolor('#f8f9fa')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'model_performance.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✅ Saved: {output_dir / 'model_performance.png'}")
    else:
        print("  ⚠️  No best model found for performance chart")
    
    print(f"\n  📁 All visualizations saved to: {output_dir.absolute()}")
    print("  Open the PNG files to view the charts!")


def calculate_inference_stats():
    """Calculate inference-related statistics."""
    print_header("⚡ INFERENCE CALCULATIONS")
    
    print_subheader("Theoretical Computation")
    
    # DenseNet-121 approximate FLOPs
    input_size = DATA_CONFIG['image_size']
    batch_size = TRAIN_CONFIG['batch_size']
    
    # DenseNet-121 has approximately 2.87 billion FLOPs for 224x224 input
    densenet_flops = 2.87e9  # FLOPs for single image
    
    print(f"  📐 Input Size: {input_size}x{input_size} pixels")
    print(f"  📦 Batch Size: {batch_size}")
    print(f"  🔢 Model FLOPs (per image): ~{densenet_flops/1e9:.2f} GFLOPs")
    print(f"  🔢 Batch FLOPs: ~{(densenet_flops * batch_size)/1e9:.2f} GFLOPs")
    
    # Memory estimation
    # Approximate memory for DenseNet-121: ~30MB for model + activations
    model_memory_mb = 92  # From checkpoint size
    activation_memory_mb = 200  # Approximate for batch_size=16
    
    print(f"\n  💾 Model Memory: ~{model_memory_mb} MB")
    print(f"  💾 Activation Memory (batch): ~{activation_memory_mb} MB")
    print(f"  💾 Total GPU Memory Required: ~{model_memory_mb + activation_memory_mb} MB")
    
    print_subheader("Speed Benchmarks (Estimated)")
    print("""
  📊 Typical Inference Times (varies by hardware):
  
  Hardware          | Single Image  | Batch (16)
  ------------------|---------------|-------------
  NVIDIA RTX 3080   | ~5 ms         | ~25 ms
  NVIDIA RTX 2060   | ~8 ms         | ~50 ms
  Intel i7 CPU      | ~100 ms       | ~800 ms
  Apple M1          | ~15 ms        | ~100 ms
""")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_all_calculations():
    """Run all calculations and display comprehensive results."""
    print("\n" + "█" * 70)
    print("█" + " " * 68 + "█")
    print("█" + "  🫁 LUNG CANCER CLASSIFICATION - COMPREHENSIVE CALCULATIONS".center(68) + "█")
    print("█" + f"     Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}".center(68) + "█")
    print("█" + " " * 68 + "█")
    print("█" * 70)
    
    # Run all calculation modules
    dataset_stats = calculate_dataset_statistics()
    checkpoint = calculate_model_performance()
    calculate_medical_metrics()
    training_stats = calculate_training_statistics()
    display_configuration()
    calculate_inference_stats()
    generate_visualizations()  # Generate and save visualization charts
    
    # Final summary
    print_header("📋 FINAL SUMMARY")
    print("""
  ✅ Dataset Statistics: Calculated class distributions and image counts
  ✅ Model Performance: Loaded checkpoint metrics and model info
  ✅ Medical Metrics: Displayed sensitivity, specificity, PPV, NPV formulas
  ✅ Training Statistics: Analyzed training progress across epochs
  ✅ Configuration: Displayed current model and training settings
  ✅ Inference Stats: Estimated computation and memory requirements
  
  💡 To get actual medical metrics with confusion matrix:
     Run: python -c "from calculations import *; evaluate_model_full()"
     (Requires running full evaluation on test set)
""")
    
    print("\n" + "=" * 70)
    print("  Calculations complete! 🎉")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_all_calculations()
