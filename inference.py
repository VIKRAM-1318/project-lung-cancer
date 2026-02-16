"""
Command-line inference script for Lung Cancer Classification.
"""
import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.predict import Predictor
from src.config import CLASS_NAMES, get_model_path


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run inference on lung X-ray/CT scan images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--image', type=str, required=True,
        help='Path to input image or directory of images'
    )
    parser.add_argument(
        '--model', type=str, default=None,
        help='Path to model checkpoint (default: models/best_model.pth)'
    )
    parser.add_argument(
        '--gradcam', action='store_true',
        help='Generate GradCAM visualization'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Path to save visualization (optional)'
    )
    parser.add_argument(
        '--show', action='store_true',
        help='Display the visualization'
    )
    
    return parser.parse_args()


def format_prediction(prediction: dict) -> str:
    """Format prediction results for display."""
    lines = [
        "\n" + "=" * 50,
        "🔬 PREDICTION RESULTS",
        "=" * 50,
        f"\n📌 Predicted Class: {prediction['predicted_class']}",
        f"📊 Confidence: {prediction['confidence'] * 100:.2f}%",
        "\n📈 All Class Probabilities:"
    ]
    
    for class_name, prob in prediction['probabilities'].items():
        bar_length = int(prob * 30)
        bar = "█" * bar_length + "░" * (30 - bar_length)
        lines.append(f"   {class_name:28s} {bar} {prob*100:6.2f}%")
        
    lines.append("=" * 50)
    
    return "\n".join(lines)


def main():
    """Main inference function."""
    args = parse_args()
    
    print("=" * 50)
    print("🫁 LUNG CANCER CLASSIFICATION - INFERENCE")
    print("=" * 50)
    
    # Load model
    model_path = args.model
    if model_path is None:
        model_path = get_model_path("best_model")
        if not model_path.exists():
            print("\n⚠️  No trained model found!")
            print("   Please train a model first using: python train_model.py")
            print(f"   Or specify a model path with --model")
            return
    
    print(f"\n📦 Loading model from: {model_path}")
    predictor = Predictor(checkpoint_path=str(model_path))
    print("✅ Model loaded successfully!")
    
    # Process input
    input_path = Path(args.image)
    
    if input_path.is_file():
        # Single image prediction
        print(f"\n🖼️  Processing: {input_path.name}")
        
        prediction = predictor.predict(str(input_path))
        print(format_prediction(prediction))
        
        # Visualization
        if args.gradcam or args.output or args.show:
            fig = predictor.visualize_prediction(
                str(input_path),
                show_gradcam=args.gradcam,
                save_path=args.output
            )
            
            if args.output:
                print(f"\n💾 Visualization saved to: {args.output}")
                
            if args.show:
                import matplotlib.pyplot as plt
                plt.show()
                
    elif input_path.is_dir():
        # Batch prediction
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        images = [f for f in input_path.iterdir() 
                  if f.suffix.lower() in image_extensions]
        
        if not images:
            print(f"\n⚠️  No images found in {input_path}")
            return
            
        print(f"\n📁 Found {len(images)} images in directory")
        
        for img_path in images:
            prediction = predictor.predict(str(img_path))
            
            print(f"\n🖼️  {img_path.name}")
            print(f"   → {prediction['predicted_class']} "
                  f"({prediction['confidence']*100:.1f}%)")
                  
    else:
        print(f"\n⚠️  Invalid path: {input_path}")
        return
    
    print("\n✅ Inference complete!")


if __name__ == "__main__":
    main()
