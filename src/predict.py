"""
Prediction and inference module for Lung Cancer Classification.
Supports single image and batch predictions with GradCAM visualization.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional
import torch
from PIL import Image
import torch.nn.functional as F

from .config import CLASS_NAMES, CLASS_COLORS, DEVICE, get_model_path
from .model import LungCancerDenseNet, GradCAM, create_model
from .dataset import get_single_image_transform


class Predictor:
    """Inference engine for lung cancer classification."""
    
    def __init__(
        self,
        model: LungCancerDenseNet = None,
        checkpoint_path: str = None,
        model_name: str = None
    ):
        """
        Initialize the predictor.
        
        Args:
            model: Pre-loaded model (optional)
            checkpoint_path: Path to model checkpoint
            model_name: DenseNet variant if creating new model
        """
        if model is not None:
            self.model = model.to(DEVICE)
        elif checkpoint_path:
            self.model = create_model(
                model_name=model_name,
                checkpoint_path=checkpoint_path
            )
        else:
            # Try to load best model
            best_model_path = get_model_path("best_model")
            if best_model_path.exists():
                self.model = create_model(checkpoint_path=str(best_model_path))
            else:
                raise ValueError("No model provided and no saved model found")
                
        self.model.eval()
        self.transform = get_single_image_transform()
        self.gradcam = GradCAM(self.model)
        
    def preprocess_image(
        self,
        image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Tuple[torch.Tensor, Image.Image]:
        """
        Preprocess an image for prediction.
        
        Args:
            image: Input image (path, PIL Image, or numpy array)
            
        Returns:
            Tuple of (preprocessed tensor, original PIL image)
        """
        if isinstance(image, (str, Path)):
            pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image).convert("RGB")
        else:
            pil_image = image.convert("RGB")
            
        # Apply transforms
        tensor = self.transform(pil_image).unsqueeze(0).to(DEVICE)
        
        return tensor, pil_image
    
    @torch.no_grad()
    def predict(
        self,
        image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Dict:
        """
        Predict the class of a single image.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with prediction results
        """
        tensor, pil_image = self.preprocess_image(image)
        
        # Get model output
        output = self.model(tensor)
        probabilities = F.softmax(output, dim=1)[0]
        
        # Get prediction
        confidence, predicted_idx = probabilities.max(0)
        predicted_class = CLASS_NAMES[predicted_idx.item()]
        
        # Get all class probabilities
        class_probs = {
            CLASS_NAMES[i]: prob.item() 
            for i, prob in enumerate(probabilities)
        }
        
        return {
            'predicted_class': predicted_class,
            'predicted_index': predicted_idx.item(),
            'confidence': confidence.item(),
            'probabilities': class_probs,
            'probabilities_tensor': probabilities.cpu().numpy()
        }
    
    def predict_with_gradcam(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        target_class: int = None
    ) -> Tuple[Dict, np.ndarray]:
        """
        Predict with GradCAM visualization.
        
        Args:
            image: Input image
            target_class: Target class for CAM (uses predicted if None)
            
        Returns:
            Tuple of (prediction dict, CAM overlay image)
        """
        tensor, pil_image = self.preprocess_image(image)
        
        # Enable gradients for GradCAM - this is crucial!
        tensor.requires_grad = True
        
        # Forward pass with gradients enabled
        self.model.eval()
        output = self.model(tensor)
        probabilities = F.softmax(output, dim=1)[0]
        
        # Get prediction
        confidence, predicted_idx = probabilities.max(0)
        predicted_class = CLASS_NAMES[predicted_idx.item()]
        
        # Get all class probabilities
        class_probs = {
            CLASS_NAMES[i]: prob.item() 
            for i, prob in enumerate(probabilities)
        }
        
        prediction = {
            'predicted_class': predicted_class,
            'predicted_index': predicted_idx.item(),
            'confidence': confidence.item(),
            'probabilities': class_probs,
            'probabilities_tensor': probabilities.detach().cpu().numpy()
        }
        
        # Generate CAM - gradients are now enabled
        cam, class_idx = self.gradcam.generate_cam(tensor, target_class)
        
        # Resize CAM to original image size
        cam_np = cam.cpu().numpy()
        cam_resized = cv2.resize(cam_np, pil_image.size)
        
        # Create heatmap with stronger colors
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam_resized), cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Resize original image to match
        original_np = np.array(pil_image.resize(pil_image.size))
        
        # Overlay with more prominent heatmap (0.5 blend for heatmap visibility)
        overlay = (heatmap * 0.5 + original_np * 0.5).astype(np.uint8)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)
        
        return prediction, overlay
    
    def predict_batch(
        self,
        images: List[Union[str, Path, Image.Image, np.ndarray]]
    ) -> List[Dict]:
        """
        Predict on a batch of images.
        
        Args:
            images: List of input images
            
        Returns:
            List of prediction dictionaries
        """
        return [self.predict(img) for img in images]
    
    def visualize_prediction(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        show_gradcam: bool = True,
        save_path: str = None
    ) -> plt.Figure:
        """
        Visualize prediction with probability chart.
        
        Args:
            image: Input image
            show_gradcam: Whether to show GradCAM overlay
            save_path: Path to save the visualization
            
        Returns:
            Matplotlib figure
        """
        if show_gradcam:
            prediction, cam_overlay = self.predict_with_gradcam(image)
        else:
            prediction = self.predict(image)
            cam_overlay = None
            
        _, pil_image = self.preprocess_image(image)
        
        # Create figure
        if show_gradcam:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        else:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
        # Original image
        axes[0].imshow(pil_image)
        axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # GradCAM overlay
        if show_gradcam:
            axes[1].imshow(cam_overlay)
            axes[1].set_title('GradCAM Activation', fontsize=12, fontweight='bold')
            axes[1].axis('off')
            prob_ax = axes[2]
        else:
            prob_ax = axes[1]
            
        # Probability bar chart
        probs = prediction['probabilities']
        classes = list(probs.keys())
        values = list(probs.values())
        
        colors = [CLASS_COLORS[i] for i in range(len(classes))]
        bars = prob_ax.barh(classes, values, color=colors)
        
        prob_ax.set_xlim(0, 1)
        prob_ax.set_xlabel('Probability', fontsize=10)
        prob_ax.set_title(
            f"Prediction: {prediction['predicted_class']}\n"
            f"Confidence: {prediction['confidence']*100:.1f}%",
            fontsize=12, fontweight='bold'
        )
        
        # Add value labels
        for bar, value in zip(bars, values):
            prob_ax.text(
                value + 0.02, bar.get_y() + bar.get_height()/2,
                f'{value*100:.1f}%',
                va='center', fontsize=9
            )
            
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig


def load_predictor(checkpoint_path: str = None) -> Predictor:
    """
    Convenience function to load a predictor.
    
    Args:
        checkpoint_path: Path to model checkpoint
        
    Returns:
        Configured Predictor instance
    """
    return Predictor(checkpoint_path=checkpoint_path)
