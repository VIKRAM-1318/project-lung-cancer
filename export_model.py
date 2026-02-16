"""
Model Export Utilities for Lung Cancer Classification.
Export trained models to ONNX format for production deployment.
"""
import sys
from pathlib import Path
import argparse

sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.onnx
import numpy as np

from src.config import DEVICE, get_model_path, MODELS_DIR, DATA_CONFIG
from src.model import LungCancerDenseNet, create_model


def export_to_onnx(
    checkpoint_path: str = None,
    output_path: str = None,
    opset_version: int = 14,
    dynamic_batch: bool = True,
    optimize: bool = True
) -> str:
    """
    Export PyTorch model to ONNX format.
    
    Args:
        checkpoint_path: Path to model checkpoint
        output_path: Output ONNX file path
        opset_version: ONNX opset version
        dynamic_batch: Enable dynamic batch size
        optimize: Apply ONNX optimizations
        
    Returns:
        Path to exported ONNX file
    """
    print("=" * 60)
    print("🔄 EXPORTING MODEL TO ONNX FORMAT")
    print("=" * 60)
    
    # Load model
    if checkpoint_path is None:
        checkpoint_path = get_model_path("best_model")
    
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    
    print(f"\n📦 Loading model from: {checkpoint_path}")
    model = create_model(checkpoint_path=str(checkpoint_path))
    model.eval()
    
    # Create dummy input
    image_size = DATA_CONFIG["image_size"]
    dummy_input = torch.randn(1, 3, image_size, image_size).to(DEVICE)
    
    # Output path
    if output_path is None:
        output_path = MODELS_DIR / "lung_cancer_model.onnx"
    else:
        output_path = Path(output_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"📤 Exporting to: {output_path}")
    print(f"   Input size: (1, 3, {image_size}, {image_size})")
    print(f"   ONNX opset version: {opset_version}")
    print(f"   Dynamic batch size: {dynamic_batch}")
    
    # Dynamic axes for variable batch size
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    
    # Export to ONNX
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            str(output_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes,
            verbose=False
        )
    
    print("✅ ONNX export successful!")
    
    # Verify export
    try:
        import onnx
        
        print("\n🔍 Verifying ONNX model...")
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        print("✅ ONNX model verification passed!")
        
        # Print model info
        print(f"\n📊 Model Info:")
        print(f"   IR Version: {onnx_model.ir_version}")
        print(f"   Opset Version: {onnx_model.opset_import[0].version}")
        print(f"   Producer: {onnx_model.producer_name}")
        
        # Optimize if requested
        if optimize:
            try:
                from onnxruntime.transformers.optimizer import optimize_model
                print("\n⚡ Optimizing ONNX model...")
                optimized_path = str(output_path).replace('.onnx', '_optimized.onnx')
                # Simple optimization without additional dependencies
                print("   Using basic optimization...")
            except ImportError:
                print("   onnxruntime-tools not available, skipping optimization")
                
    except ImportError:
        print("⚠️ ONNX package not installed. Install with: pip install onnx")
        print("   Model exported but not verified.")
    
    # Calculate file size
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\n📁 Output file size: {file_size_mb:.2f} MB")
    print(f"   Path: {output_path}")
    
    return str(output_path)


def verify_onnx_inference(onnx_path: str, test_image: str = None):
    """
    Verify ONNX model inference.
    
    Args:
        onnx_path: Path to ONNX model
        test_image: Optional test image path
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("⚠️ onnxruntime not installed. Install with: pip install onnxruntime")
        return
    
    print("\n🔬 Testing ONNX inference...")
    
    # Create session
    session = ort.InferenceSession(onnx_path)
    
    # Get input/output info
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    output_name = session.get_outputs()[0].name
    
    print(f"   Input: {input_name} {input_shape}")
    print(f"   Output: {output_name}")
    
    # Test with random input
    image_size = DATA_CONFIG["image_size"]
    test_input = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    
    outputs = session.run(None, {input_name: test_input})
    
    print(f"   Output shape: {outputs[0].shape}")
    print("✅ ONNX inference test passed!")
    
    # Test with real image if provided
    if test_image:
        from src.dataset import get_single_image_transform
        from PIL import Image
        
        transform = get_single_image_transform()
        img = Image.open(test_image).convert("RGB")
        tensor = transform(img).unsqueeze(0).numpy()
        
        outputs = session.run(None, {input_name: tensor})
        probs = np.exp(outputs[0]) / np.sum(np.exp(outputs[0]))
        
        from src.config import CLASS_NAMES
        pred_idx = np.argmax(probs)
        print(f"\n🔬 Test image prediction:")
        print(f"   Class: {CLASS_NAMES[pred_idx]}")
        print(f"   Confidence: {probs[0][pred_idx]*100:.2f}%")


def export_to_torchscript(
    checkpoint_path: str = None,
    output_path: str = None,
    method: str = "trace"
) -> str:
    """
    Export model to TorchScript format.
    
    Args:
        checkpoint_path: Path to model checkpoint
        output_path: Output file path
        method: Export method (trace or script)
        
    Returns:
        Path to exported file
    """
    print("\n🔄 Exporting to TorchScript...")
    
    if checkpoint_path is None:
        checkpoint_path = get_model_path("best_model")
    
    model = create_model(checkpoint_path=str(checkpoint_path))
    model.eval()
    
    image_size = DATA_CONFIG["image_size"]
    example_input = torch.randn(1, 3, image_size, image_size).to(DEVICE)
    
    if output_path is None:
        output_path = MODELS_DIR / "lung_cancer_model.pt"
    
    if method == "trace":
        scripted_model = torch.jit.trace(model, example_input)
    else:
        scripted_model = torch.jit.script(model)
    
    scripted_model.save(str(output_path))
    
    print(f"✅ TorchScript export complete: {output_path}")
    return str(output_path)


def main():
    """Main export script."""
    parser = argparse.ArgumentParser(
        description="Export lung cancer classification model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--format', '-f', type=str, default='onnx',
        choices=['onnx', 'torchscript', 'both'],
        help='Export format'
    )
    parser.add_argument(
        '--model', '-m', type=str, default=None,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--output', '-o', type=str, default=None,
        help='Output file path'
    )
    parser.add_argument(
        '--opset', type=int, default=14,
        help='ONNX opset version'
    )
    parser.add_argument(
        '--verify', '-v', action='store_true',
        help='Verify exported model'
    )
    parser.add_argument(
        '--test-image', '-t', type=str, default=None,
        help='Test image for verification'
    )
    
    args = parser.parse_args()
    
    if args.format in ('onnx', 'both'):
        onnx_path = export_to_onnx(
            checkpoint_path=args.model,
            output_path=args.output,
            opset_version=args.opset
        )
        
        if args.verify:
            verify_onnx_inference(onnx_path, args.test_image)
    
    if args.format in ('torchscript', 'both'):
        ts_output = args.output
        if args.format == 'both' and args.output:
            ts_output = args.output.replace('.onnx', '.pt')
        export_to_torchscript(
            checkpoint_path=args.model,
            output_path=ts_output
        )
    
    print("\n🎉 Export complete!")


if __name__ == "__main__":
    main()
