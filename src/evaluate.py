"""
Evaluation metrics and visualization for Lung Cancer Classification.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_recall_fscore_support, roc_curve, auc,
    accuracy_score
)
from tqdm import tqdm

from .config import CLASS_NAMES, CLASS_COLORS, DEVICE, LOGS_DIR
from .model import LungCancerDenseNet


class Evaluator:
    """Comprehensive model evaluation with various metrics."""
    
    def __init__(self, model: LungCancerDenseNet, class_names: List[str] = None):
        """
        Initialize the evaluator.
        
        Args:
            model: Trained DenseNet model
            class_names: List of class names
        """
        self.model = model.to(DEVICE)
        self.model.eval()
        self.class_names = class_names or CLASS_NAMES
        
    @torch.no_grad()
    def get_predictions(
        self,
        data_loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get model predictions on a dataset.
        
        Args:
            data_loader: Data loader to evaluate
            
        Returns:
            Tuple of (true labels, predicted labels, probability scores)
        """
        all_labels = []
        all_preds = []
        all_probs = []
        
        for images, labels in tqdm(data_loader, desc="Evaluating"):
            images = images.to(DEVICE)
            
            outputs = self.model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)
            
            all_labels.extend(labels.numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
        return (
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs)
        )
    
    def calculate_specificity(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> np.ndarray:
        """
        Calculate specificity (True Negative Rate) for each class.
        
        Formula for multi-class classification:
            Specificity_i = TN_i / (TN_i + FP_i)
        
        where:
            TN_i = True Negatives for class i
            FP_i = False Positives for class i
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Array of specificity values for each class
        """
        cm = confusion_matrix(y_true, y_pred)
        n_classes = len(self.class_names)
        specificities = []
        
        for i in range(n_classes):
            # True Positives
            tp = cm[i, i]
            # False Negatives (row sum - TP)
            fn = cm[i, :].sum() - tp
            # False Positives (column sum - TP)
            fp = cm[:, i].sum() - tp
            # True Negatives
            tn = cm.sum() - tp - fn - fp
            
            # Calculate specificity
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            specificities.append(specificity)
        
        return np.array(specificities)
    
    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict:
        """
        Calculate core evaluation metrics.
        
        Focuses on 4 essential metrics:
        1. Accuracy - Overall correctness
        2. Sensitivity (Recall) - True Positive Rate
        3. Specificity - True Negative Rate
        4. F1 Score - Harmonic mean of Precision and Recall
        
        Mathematical Formulations:
        ---------------------------
        Accuracy = (TP₁ + TP₂ + ... + TPₙ) / Total_Samples
        
        Sensitivity_i = TP_i / (TP_i + FN_i)
        Specificity_i = TN_i / (TN_i + FP_i)
        
        Precision_i = TP_i / (TP_i + FP_i)
        F1_Score_i = 2 × (Precision_i × Sensitivity_i) / (Precision_i + Sensitivity_i)
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary containing:
            - accuracy: Overall accuracy
            - sensitivity_per_class: Sensitivity for each class
            - specificity_per_class: Specificity for each class
            - f1_per_class: F1 score for each class
            - sensitivity_macro: Macro-average sensitivity
            - specificity_macro: Macro-average specificity
            - f1_macro: Macro-average F1 score
            - support_per_class: Number of samples per class
        """
        # Overall accuracy
        accuracy = accuracy_score(y_true, y_pred)
        
        # Sensitivity (Recall) and F1 per class
        _, sensitivity, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        # Specificity per class
        specificity = self.calculate_specificity(y_true, y_pred)
        
        # Macro averages
        sensitivity_macro = np.mean(sensitivity)
        specificity_macro = np.mean(specificity)
        f1_macro = np.mean(f1)
        
        metrics = {
            'accuracy': accuracy,
            'sensitivity_per_class': sensitivity.tolist(),
            'specificity_per_class': specificity.tolist(),
            'f1_per_class': f1.tolist(),
            'support_per_class': support.tolist(),
            'sensitivity_macro': sensitivity_macro,
            'specificity_macro': specificity_macro,
            'f1_macro': f1_macro,
        }
        
        return metrics
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: str = None,
        normalize: bool = True
    ) -> plt.Figure:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save the figure
            normalize: Whether to normalize the matrix
            
        Returns:
            Matplotlib figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'
            
        fig, ax = plt.subplots(figsize=(12, 10))
        
        sns.heatmap(
            cm, annot=True, fmt=fmt, cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            ax=ax, cbar=True,
            annot_kws={'size': 10}
        )
        
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Rotate x labels for readability
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved confusion matrix to {save_path}")
            
        return fig
    
    def plot_core_metrics_summary(
        self,
        metrics: Dict,
        save_path: str = None
    ) -> plt.Figure:
        """
        Plot comprehensive summary of core metrics.
        
        Creates a 2x2 dashboard showing:
        1. Per-class metrics comparison
        2. Macro-average metrics
        3. Overall accuracy gauge
        4. Metrics formulation reference
        
        Args:
            metrics: Metrics dictionary
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        # Panel 1: Per-class metrics grouped bar chart
        ax1 = fig.add_subplot(gs[0, :])
        x = np.arange(len(self.class_names))
        width = 0.25
        
        sensitivity = metrics['sensitivity_per_class']
        specificity = metrics['specificity_per_class']
        f1 = metrics['f1_per_class']
        
        ax1.bar(x - width, sensitivity, width, label='Sensitivity', color='#28a745', alpha=0.8)
        ax1.bar(x, specificity, width, label='Specificity', color='#007bff', alpha=0.8)
        ax1.bar(x + width, f1, width, label='F1 Score', color='#ffc107', alpha=0.8)
        
        ax1.set_xlabel('Class', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax1.set_title('Per-Class Core Metrics Comparison', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax1.legend(loc='upper right', fontsize=10)
        ax1.set_ylim(0, 1.1)
        ax1.grid(True, axis='y', alpha=0.3)
        ax1.axhline(y=0.85, color='red', linestyle='--', alpha=0.5, label='Target (85%)')
        
        # Panel 2: Macro-average comparison
        ax2 = fig.add_subplot(gs[1, 0])
        macro_metrics = {
            'Sensitivity': metrics['sensitivity_macro'],
            'Specificity': metrics['specificity_macro'],
            'F1 Score': metrics['f1_macro'],
            'Accuracy': metrics['accuracy']
        }
        colors_macro = ['#28a745', '#007bff', '#ffc107', '#dc3545']
        bars = ax2.barh(list(macro_metrics.keys()), list(macro_metrics.values()), 
                        color=colors_macro, alpha=0.8)
        
        for bar, val in zip(bars, macro_metrics.values()):
            ax2.text(val + 0.02, bar.get_y() + bar.get_height()/2, 
                    f'{val*100:.1f}%', va='center', fontsize=11, fontweight='bold')
        
        ax2.set_xlim(0, 1.1)
        ax2.set_xlabel('Score', fontsize=12, fontweight='bold')
        ax2.set_title('Macro-Average Metrics', fontsize=14, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        ax2.axvline(x=0.85, color='red', linestyle='--', alpha=0.5)
        
        # Panel 3: Formulation reference
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.axis('off')
        
        formula_text = f"""
        CORE METRICS FORMULATIONS
        ═══════════════════════════════════════
        
        Accuracy = (TP₁+...+TP₆) / Total
                 = {metrics['accuracy']*100:.2f}%
        
        Sensitivity_i = TP_i / (TP_i + FN_i)
        Macro Avg    = {metrics['sensitivity_macro']*100:.2f}%
        
        Specificity_i = TN_i / (TN_i + FP_i)
        Macro Avg    = {metrics['specificity_macro']*100:.2f}%
        
        F1_Score_i = 2×(P_i×S_i)/(P_i+S_i)
        Macro Avg  = {metrics['f1_macro']*100:.2f}%
        
        ═══════════════════════════════════════
        TP: True Positive  | FN: False Negative
        TN: True Negative  | FP: False Positive
        P: Precision       | S: Sensitivity
        """
        
        ax3.text(0.1, 0.9, formula_text, transform=ax3.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
        ax3.set_title('Mathematical Formulations', fontsize=14, fontweight='bold')
        
        plt.suptitle('🫁 Core Evaluation Metrics Dashboard', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved core metrics summary to {save_path}")
            
        return fig
    
    def plot_metrics_bar(
        self,
        metrics: Dict,
        save_path: str = None
    ) -> plt.Figure:
        """
        Plot per-class core metrics as grouped bar chart.
        
        Shows Sensitivity, Specificity, and F1 Score for each class.
        
        Args:
            metrics: Metrics dictionary
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(14, 6))
        
        x = np.arange(len(self.class_names))
        width = 0.25
        
        sensitivity = metrics['sensitivity_per_class']
        specificity = metrics['specificity_per_class']
        f1 = metrics['f1_per_class']
        
        bars1 = ax.bar(x - width, sensitivity, width, label='Sensitivity', color='#28a745')
        bars2 = ax.bar(x, specificity, width, label='Specificity', color='#007bff')
        bars3 = ax.bar(x + width, f1, width, label='F1 Score', color='#ffc107')
        
        ax.set_xlabel('Class', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Per-Class Core Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.legend(loc='upper right')
        ax.set_ylim(0, 1.1)
        ax.grid(True, axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.2f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)
                           
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved metrics bar chart to {save_path}")
            
        return fig
    
    def generate_report(
        self,
        data_loader: DataLoader,
        save_dir: str = None
    ) -> Dict:
        """
        Generate comprehensive evaluation report.
        
        Args:
            data_loader: Data loader to evaluate
            save_dir: Directory to save visualizations
            
        Returns:
            Dictionary with all metrics and paths to visualizations
        """
        if save_dir is None:
            save_dir = LOGS_DIR / "evaluation"
        else:
            save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        
        print("\n📊 Generating evaluation report...")
        
        # Get predictions
        y_true, y_pred, y_probs = self.get_predictions(data_loader)
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_true, y_pred)
        
        # Print summary
        print("\n" + "=" * 70)
        print("📈 CORE EVALUATION METRICS RESULTS")
        print("=" * 70)
        print(f"\n🎯 Overall Accuracy: {metrics['accuracy'] * 100:.2f}%")
        print(f"\n📊 Macro-Average Metrics:")
        print(f"   • Sensitivity (Recall): {metrics['sensitivity_macro'] * 100:.2f}%")
        print(f"   • Specificity:          {metrics['specificity_macro'] * 100:.2f}%")
        print(f"   • F1 Score:             {metrics['f1_macro'] * 100:.2f}%")
        
        print("\n📋 Per-Class Metrics:")
        print(f"  {'Class':<30} | {'Sensitivity':<12} | {'Specificity':<12} | {'F1 Score':<12}")
        print(f"  {'-'*30}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}")
        for i, class_name in enumerate(self.class_names):
            sens = metrics['sensitivity_per_class'][i]
            spec = metrics['specificity_per_class'][i]
            f1 = metrics['f1_per_class'][i]
            print(f"  {class_name:<30} | {sens*100:>10.2f}% | {spec*100:>10.2f}% | {f1*100:>10.2f}%")
        print("=" * 70)
        
        # Generate and save visualizations
        cm_path = save_dir / "confusion_matrix.png"
        metrics_summary_path = save_dir / "core_metrics_summary.png"
        metrics_bar_path = save_dir / "metrics_bar.png"
        
        self.plot_confusion_matrix(y_true, y_pred, save_path=str(cm_path))
        self.plot_core_metrics_summary(metrics, save_path=str(metrics_summary_path))
        self.plot_metrics_bar(metrics, save_path=str(metrics_bar_path))
        
        # Add paths to return
        metrics['visualization_paths'] = {
            'confusion_matrix': str(cm_path),
            'core_metrics_summary': str(metrics_summary_path),
            'metrics_bar': str(metrics_bar_path)
        }
        
        print(f"\n✅ Visualizations saved to {save_dir}")
        
        return metrics


def evaluate_model(
    model: LungCancerDenseNet,
    data_loader: DataLoader,
    save_dir: str = None
) -> Dict:
    """
    Convenience function to evaluate a model.
    
    Args:
        model: Trained model
        data_loader: Data loader to evaluate
        save_dir: Directory to save results
        
    Returns:
        Evaluation metrics
    """
    evaluator = Evaluator(model)
    return evaluator.generate_report(data_loader, save_dir)
