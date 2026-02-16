"""
Batch Processing Script for Lung Cancer Classification.
Process multiple images from a directory with progress tracking.
"""
import sys
import os
from pathlib import Path
import argparse
from datetime import datetime
from typing import List, Dict
import json
import csv

sys.path.insert(0, str(Path(__file__).parent))

from tqdm import tqdm
import pandas as pd

from src.config import CLASS_NAMES, get_model_path
from src.predict import Predictor


def process_batch(
    input_dir: str,
    output_dir: str = None,
    model_path: str = None,
    generate_gradcam: bool = False,
    output_format: str = "csv",
    recursive: bool = False
) -> Dict:
    """
    Process all images in a directory.
    
    Args:
        input_dir: Directory containing images
        output_dir: Directory to save results
        model_path: Path to model checkpoint
        generate_gradcam: Whether to generate GradCAM visualizations
        output_format: Output format (csv, json, both)
        recursive: Whether to search subdirectories
        
    Returns:
        Processing summary dictionary
    """
    input_path = Path(input_dir)
    
    if not input_path.exists():
        print(f"❌ Input directory not found: {input_dir}")
        return {"error": "Input directory not found"}
    
    # Setup output directory
    if output_dir is None:
        output_dir = input_path / "results"
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    if recursive:
        images = []
        for ext in image_extensions:
            images.extend(input_path.rglob(f'*{ext}'))
            images.extend(input_path.rglob(f'*{ext.upper()}'))
    else:
        images = [f for f in input_path.iterdir() 
                  if f.suffix.lower() in image_extensions]
    
    if not images:
        print(f"❌ No images found in {input_dir}")
        return {"error": "No images found"}
    
    print(f"📁 Found {len(images)} images to process")
    
    # Load model
    if model_path is None:
        model_path = get_model_path("best_model")
    
    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        print("   Please train a model first: python train_model.py")
        return {"error": "Model not found"}
    
    print(f"📦 Loading model from: {model_path}")
    predictor = Predictor(checkpoint_path=str(model_path))
    print("✅ Model loaded successfully!")
    
    # Process images
    results = []
    errors = []
    
    # Create GradCAM output directory
    if generate_gradcam:
        gradcam_dir = output_path / "gradcam"
        gradcam_dir.mkdir(exist_ok=True)
    
    print("\n🔍 Processing images...")
    
    for img_path in tqdm(images, desc="Processing"):
        try:
            # Get prediction
            prediction = predictor.predict(str(img_path))
            
            # Save GradCAM if requested
            gradcam_path = None
            if generate_gradcam:
                try:
                    _, gradcam_overlay = predictor.predict_with_gradcam(str(img_path))
                    gradcam_filename = f"{img_path.stem}_gradcam.png"
                    gradcam_path = gradcam_dir / gradcam_filename
                    
                    from PIL import Image
                    Image.fromarray(gradcam_overlay).save(str(gradcam_path))
                except Exception as e:
                    print(f"  ⚠️ GradCAM failed for {img_path.name}: {e}")
            
            # Store result
            result = {
                "filename": img_path.name,
                "filepath": str(img_path),
                "predicted_class": prediction["predicted_class"],
                "predicted_index": prediction["predicted_index"],
                "confidence": round(prediction["confidence"], 4),
                "gradcam_path": str(gradcam_path) if gradcam_path else None,
            }
            
            # Add all class probabilities
            for cls_name, prob in prediction["probabilities"].items():
                result[f"prob_{cls_name.replace(' ', '_').lower()}"] = round(prob, 4)
            
            results.append(result)
            
        except Exception as e:
            errors.append({
                "filename": img_path.name,
                "filepath": str(img_path),
                "error": str(e)
            })
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if output_format in ("csv", "both"):
        csv_path = output_path / f"predictions_{timestamp}.csv"
        df = pd.DataFrame(results)
        df.to_csv(csv_path, index=False)
        print(f"💾 CSV saved: {csv_path}")
    
    if output_format in ("json", "both"):
        json_path = output_path / f"predictions_{timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump({
                "metadata": {
                    "timestamp": datetime.now().isoformat(),
                    "total_images": len(images),
                    "successful": len(results),
                    "errors": len(errors),
                    "input_directory": str(input_path),
                    "model_path": str(model_path)
                },
                "results": results,
                "errors": errors
            }, f, indent=2)
        print(f"💾 JSON saved: {json_path}")
    
    # Generate summary
    summary = generate_summary(results, output_path, timestamp)
    
    return {
        "total_images": len(images),
        "successful": len(results),
        "errors": len(errors),
        "output_directory": str(output_path),
        "summary": summary
    }


def generate_summary(results: List[Dict], output_path: Path, timestamp: str) -> Dict:
    """Generate and save a processing summary."""
    if not results:
        return {}
    
    # Count predictions by class
    class_counts = {}
    for r in results:
        cls = r["predicted_class"]
        class_counts[cls] = class_counts.get(cls, 0) + 1
    
    # Calculate statistics
    confidences = [r["confidence"] for r in results]
    avg_confidence = sum(confidences) / len(confidences)
    min_confidence = min(confidences)
    max_confidence = max(confidences)
    
    summary = {
        "class_distribution": class_counts,
        "confidence_stats": {
            "average": round(avg_confidence, 4),
            "minimum": round(min_confidence, 4),
            "maximum": round(max_confidence, 4)
        }
    }
    
    # Save summary
    summary_path = output_path / f"summary_{timestamp}.txt"
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("LUNG CANCER CLASSIFICATION - BATCH PROCESSING SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Images Processed: {len(results)}\n\n")
        
        f.write("CLASS DISTRIBUTION:\n")
        f.write("-" * 40 + "\n")
        for cls, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            pct = (count / len(results)) * 100
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            f.write(f"  {cls:30s} {bar} {count:4d} ({pct:.1f}%)\n")
        
        f.write("\nCONFIDENCE STATISTICS:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Average Confidence: {avg_confidence*100:.2f}%\n")
        f.write(f"  Minimum Confidence: {min_confidence*100:.2f}%\n")
        f.write(f"  Maximum Confidence: {max_confidence*100:.2f}%\n")
        
        f.write("\n" + "=" * 60 + "\n")
        f.write("Report generated by Lung Cancer Classification System\n")
    
    print(f"📊 Summary saved: {summary_path}")
    
    # Print summary to console
    print("\n" + "=" * 60)
    print("📊 PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Total processed: {len(results)} images\n")
    print("Class Distribution:")
    for cls, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        pct = (count / len(results)) * 100
        print(f"  {cls:30s} {count:4d} ({pct:.1f}%)")
    print(f"\nAverage Confidence: {avg_confidence*100:.2f}%")
    print("=" * 60)
    
    return summary


def main():
    """Main entry point for batch processing."""
    parser = argparse.ArgumentParser(
        description="Batch process lung images for classification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--input', '-i', type=str, required=True,
        help='Input directory containing images'
    )
    parser.add_argument(
        '--output', '-o', type=str, default=None,
        help='Output directory for results'
    )
    parser.add_argument(
        '--model', '-m', type=str, default=None,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--gradcam', '-g', action='store_true',
        help='Generate GradCAM visualizations'
    )
    parser.add_argument(
        '--format', '-f', type=str, default='both',
        choices=['csv', 'json', 'both'],
        help='Output format'
    )
    parser.add_argument(
        '--recursive', '-r', action='store_true',
        help='Search subdirectories recursively'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🫁 LUNG CANCER CLASSIFICATION - BATCH PROCESSING")
    print("=" * 60)
    
    result = process_batch(
        input_dir=args.input,
        output_dir=args.output,
        model_path=args.model,
        generate_gradcam=args.gradcam,
        output_format=args.format,
        recursive=args.recursive
    )
    
    if "error" in result:
        print(f"\n❌ Processing failed: {result['error']}")
    else:
        print(f"\n✅ Batch processing complete!")
        print(f"   Results saved to: {result['output_directory']}")


if __name__ == "__main__":
    main()
