"""
DenseNet model architecture for Lung Cancer Classification.
Supports DenseNet121, DenseNet169, and DenseNet201 with transfer learning.
"""
import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple, Optional
import torch.nn.functional as F

from .config import MODEL_CONFIG, NUM_CLASSES, DEVICE


class LungCancerDenseNet(nn.Module):
    """
    DenseNet-based model for lung cancer classification.
    Uses transfer learning from ImageNet pre-trained weights.
    """
    
    def __init__(
        self,
        model_name: str = None,
        num_classes: int = None,
        pretrained: bool = None,
        freeze_backbone: bool = None,
        dropout_rate: float = None
    ):
        """
        Initialize the DenseNet model.
        
        Args:
            model_name: DenseNet variant (densenet121, densenet169, densenet201)
            num_classes: Number of output classes
            pretrained: Whether to use ImageNet pretrained weights
            freeze_backbone: Whether to freeze the backbone layers
            dropout_rate: Dropout rate before the final classifier
        """
        super().__init__()
        
        # Use config values if not provided
        if model_name is None:
            model_name = MODEL_CONFIG["model_name"]
        if num_classes is None:
            num_classes = NUM_CLASSES
        if pretrained is None:
            pretrained = MODEL_CONFIG["pretrained"]
        if freeze_backbone is None:
            freeze_backbone = MODEL_CONFIG["freeze_backbone"]
        if dropout_rate is None:
            dropout_rate = MODEL_CONFIG["dropout_rate"]
            
        self.model_name = model_name
        self.num_classes = num_classes
        
        # Load the appropriate DenseNet variant
        self.backbone = self._get_backbone(model_name, pretrained)
        
        # Get the number of features from the backbone
        num_features = self.backbone.classifier.in_features
        
        # Replace the classifier with our custom head
        self.backbone.classifier = nn.Identity()
        
        # Custom classifier head with dropout
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Linear(256, num_classes)
        )
        
        # Freeze backbone if specified
        if freeze_backbone:
            self._freeze_backbone()
            
    def _get_backbone(self, model_name: str, pretrained: bool) -> nn.Module:
        """Load the specified DenseNet backbone."""
        weights = "IMAGENET1K_V1" if pretrained else None
        
        if model_name == "densenet121":
            return models.densenet121(weights=weights)
        elif model_name == "densenet169":
            return models.densenet169(weights=weights)
        elif model_name == "densenet201":
            return models.densenet201(weights=weights)
        else:
            raise ValueError(f"Unknown model: {model_name}. Choose from densenet121, densenet169, densenet201")
    
    def _freeze_backbone(self):
        """Freeze all backbone layers except the classifier."""
        for param in self.backbone.parameters():
            param.requires_grad = False
            
    def unfreeze_backbone(self):
        """Unfreeze all backbone layers for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
            
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Extract features using backbone
        features = self.backbone(x)
        
        # Apply classifier
        logits = self.classifier(features)
        
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get feature embeddings before the classifier.
        Useful for visualization and analysis.
        
        Args:
            x: Input tensor
            
        Returns:
            Feature embeddings
        """
        return self.backbone(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions.
        
        Args:
            x: Input tensor
            
        Returns:
            Probability tensor of shape (batch_size, num_classes)
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for model interpretability.
    Visualizes which regions of the image the model focuses on.
    """
    
    def __init__(self, model: LungCancerDenseNet, target_layer: str = "features"):
        """
        Initialize GradCAM.
        
        Args:
            model: The DenseNet model
            target_layer: Name of the target layer for visualization
        """
        self.model = model
        self.gradients = None
        self.activations = None
        
        # Register hooks on the target layer
        target = dict(model.backbone.named_modules())[target_layer]
        target.register_forward_hook(self._save_activation)
        target.register_full_backward_hook(self._save_gradient)
        
    def _save_activation(self, module, input, output):
        """Save forward pass activations."""
        self.activations = output.detach()
        
    def _save_gradient(self, module, grad_input, grad_output):
        """Save backward pass gradients."""
        self.gradients = grad_output[0].detach()
        
    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> Tuple[torch.Tensor, int]:
        """
        Generate class activation map.
        
        Args:
            input_tensor: Input image tensor (1, 3, H, W)
            target_class: Target class index (uses predicted class if None)
            
        Returns:
            Tuple of (CAM heatmap, predicted/target class)
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
            
        # Backward pass for the target class
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Calculate CAM
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        # Weight the activations by the gradients
        for i in range(self.activations.shape[1]):
            self.activations[0, i, :, :] *= pooled_gradients[i]
            
        # Average across channels
        cam = torch.mean(self.activations, dim=1).squeeze()
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam, target_class


def create_model(
    model_name: str = None,
    pretrained: bool = True,
    checkpoint_path: str = None
) -> LungCancerDenseNet:
    """
    Factory function to create and optionally load a model.
    
    Args:
        model_name: DenseNet variant to use
        pretrained: Whether to use pretrained weights
        checkpoint_path: Path to load model checkpoint
        
    Returns:
        Initialized LungCancerDenseNet model
    """
    model = LungCancerDenseNet(
        model_name=model_name,
        pretrained=pretrained
    )
    
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded model checkpoint from {checkpoint_path}")
        
    return model.to(DEVICE)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count total and trainable parameters.
    
    Args:
        model: PyTorch model
        
    Returns:
        Tuple of (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
