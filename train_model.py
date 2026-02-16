"""
Main training script for Lung Cancer Classification with DenseNet.
"""
import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import TRAIN_CONFIG, MODEL_CONFIG, DATA_DIR
from src.train import train_model
from src.utils import set_seed, print_dataset_stats, create_data_directories


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train DenseNet model for Lung Cancer Classification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument(
        '--data_dir', type=str, default=None,
        help='Path to data directory (default: data/)'
    )
    
    # Model arguments
    parser.add_argument(
        '--model', type=str, default=MODEL_CONFIG["model_name"],
        choices=['densenet121', 'densenet169', 'densenet201'],
        help='DenseNet variant to use'
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs', type=int, default=TRAIN_CONFIG["num_epochs"],
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size', type=int, default=TRAIN_CONFIG["batch_size"],
        help='Batch size for training'
    )
    parser.add_argument(
        '--learning_rate', type=float, default=TRAIN_CONFIG["learning_rate"],
        help='Learning rate'
    )
    parser.add_argument(
        '--experiment_name', type=str, default='lung_cancer_densenet',
        help='Name for experiment (used in logging)'
    )
    
    # Other arguments
    parser.add_argument(
        '--resume', type=str, default=None,
        help='Path to checkpoint to resume training from'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--dry_run', action='store_true',
        help='Run a quick test without full training'
    )
    parser.add_argument(
        '--setup', action='store_true',
        help='Only create data directories and exit'
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    print("=" * 60)
    print("🫁 LUNG CANCER CLASSIFICATION WITH DENSENET")
    print("=" * 60)
    
    # Setup mode - just create directories
    if args.setup:
        print("\n📁 Creating data directories...")
        create_data_directories(args.data_dir or DATA_DIR)
        print("\n✅ Setup complete! Add your images to the directories above.")
        print("\nExpected class folders:")
        print("  - normal/        : Normal lung tissue images")
        print("  - benign/        : Benign lung tumor images")
        print("  - malignant/     : Malignant lung tumor images")
        print("  - adenocarcinoma/: Lung adenocarcinoma images")
        print("  - squamous_cell/ : Squamous cell carcinoma images")
        print("  - large_cell/    : Large cell carcinoma images")
        return
    
    # Check data directory
    data_dir = Path(args.data_dir) if args.data_dir else DATA_DIR
    train_dir = data_dir / "train"
    
    if not train_dir.exists():
        print("\n⚠️  Training data directory not found!")
        print(f"   Expected: {train_dir}")
        print("\n   Run with --setup flag to create directories:")
        print("   python train_model.py --setup")
        return
    
    # Print dataset stats
    print_dataset_stats(data_dir)
    
    # Dry run mode
    if args.dry_run:
        args.epochs = 1
        args.batch_size = 4
        print("\n🔧 DRY RUN MODE: Training for 1 epoch with batch size 4")
    
    print(f"\n📋 Training Configuration:")
    print(f"   Model: {args.model}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch Size: {args.batch_size}")
    print(f"   Learning Rate: {args.learning_rate}")
    print(f"   Experiment: {args.experiment_name}")
    
    if args.resume:
        print(f"   Resuming from: {args.resume}")
    
    # Train the model
    model, history = train_model(
        data_dir=args.data_dir,
        model_name=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        experiment_name=args.experiment_name,
        resume_from=args.resume
    )
    
    print("\n🎉 Training complete!")
    print("   Best model saved to: models/best_model.pth")
    print("   View training logs: tensorboard --logdir logs/")


if __name__ == "__main__":
    main()
