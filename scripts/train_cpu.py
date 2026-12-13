"""
Train baseline models on CPU with small batches
"""
import sys
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from models.baselines.audio_cnn import AudioDataset, AudioCNN, AudioTrainer
from models.baselines.visual_cnn import VisualDataset, SimpleVisualCNN as VisualCNN, VisualTrainer

def train_audio_model():
    """Train audio-only model"""
    print("=" * 60)
    print("TRAINING AUDIO-ONLY MODEL (CPU)")
    print("=" * 60)
    
    device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Paths
    splits_dir = project_root / "data" / "splits"
    output_dir = project_root / "experiments" / "baseline_audio"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    test_df = pd.read_csv(splits_dir / "test_split.csv")
    
    # Use smaller subset for CPU
    train_df = train_df.head(200)  # 200 samples
    val_df = val_df.head(50)       # 50 samples
    test_df = test_df.head(50)     # 50 samples
    
    print(f"\nDataset sizes (subset for CPU):")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Val: {len(val_df)} samples")
    print(f"  Test: {len(test_df)} samples")
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = AudioDataset(train_df)
    val_dataset = AudioDataset(val_df)
    test_dataset = AudioDataset(test_df)
    
    # Small batch size for CPU
    batch_size = 8
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"\nData loaders created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Create model
    print("\nCreating model...")
    model = AudioCNN(num_classes=8)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
    trainer = AudioTrainer(model, device=device)
    
    # Train for fewer epochs
    print("\n" + "=" * 60)
    print("STARTING TRAINING (5 epochs)")
    print("=" * 60)
    
    model_save_path = output_dir / "audio_cnn_cpu.pth"
    history = trainer.train(train_loader, val_loader, num_epochs=5, save_path=model_save_path)
    
    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Val')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history['train_acc'], label='Train')
    axes[1].plot(history['val_acc'], label='Val')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "training_history_cpu.png", dpi=150)
    plt.show()
    
    # Evaluate
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)
    
    # Load best model
    checkpoint = torch.load(model_save_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    results = trainer.evaluate(test_loader)
    
    print(f"\nTest Accuracy: {results['accuracy']*100:.2f}%")
    
    # Save results
    import pickle
    results_path = output_dir / "results_cpu.pkl"
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    
    # Save summary
    summary_path = output_dir / "summary_cpu.txt"
    with open(summary_path, 'w') as f:
        f.write("Audio-Only CNN Results (CPU)\n")
        f.write("=" * 40 + "\n")
        f.write(f"Test Accuracy: {results['accuracy']*100:.2f}%\n")
        f.write(f"Train Samples: {len(train_df)}\n")
        f.write(f"Val Samples: {len(val_df)}\n")
        f.write(f"Test Samples: {len(test_df)}\n")
        f.write(f"Best Val Accuracy: {checkpoint['val_acc']:.2f}%\n")
    
    print(f"\n✓ Results saved to: {output_dir}")
    
    return results

def train_visual_model():
    """Train visual-only model"""
    print("\n" + "=" * 60)
    print("TRAINING VISUAL-ONLY MODEL (CPU)")
    print("=" * 60)
    
    device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Paths
    splits_dir = project_root / "data" / "splits"
    output_dir = project_root / "experiments" / "baseline_visual"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    test_df = pd.read_csv(splits_dir / "test_split.csv")
    
    # Very small subset for CPU (video is memory intensive)
    train_df = train_df.head(50)   # 50 samples
    val_df = val_df.head(20)       # 20 samples
    test_df = test_df.head(20)     # 20 samples
    
    print(f"\nDataset sizes (small subset for CPU):")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Val: {len(val_df)} samples")
    print(f"  Test: {len(test_df)} samples")
    
    # Create datasets with very few frames
    print("\nCreating datasets...")
    train_dataset = VisualDataset(train_df, max_frames=10)  # Only 10 frames
    val_dataset = VisualDataset(val_df, max_frames=10)
    test_dataset = VisualDataset(test_df, max_frames=10)
    
    # Very small batch size for CPU
    batch_size = 2
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"\nData loaders created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Create model (no pretrained weights for speed)
    print("\nCreating model...")
    model = VisualCNN(num_classes=8, backbone='resnet18', pretrained=False)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
    trainer = VisualTrainer(model, device=device)
    
    # Train for very few epochs
    print("\n" + "=" * 60)
    print("STARTING TRAINING (3 epochs)")
    print("=" * 60)
    
    model_save_path = output_dir / "visual_cnn_cpu.pth"
    history = trainer.train(train_loader, val_loader, num_epochs=3, save_path=model_save_path)
    
    # Evaluate
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)
    
    # Load best model
    checkpoint = torch.load(model_save_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    results = trainer.evaluate(test_loader)
    
    print(f"\nTest Accuracy: {results['accuracy']*100:.2f}%")
    
    # Save results
    import pickle
    results_path = output_dir / "results_cpu.pkl"
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    
    # Save summary
    summary_path = output_dir / "summary_cpu.txt"
    with open(summary_path, 'w') as f:
        f.write("Visual-Only CNN Results (CPU)\n")
        f.write("=" * 40 + "\n")
        f.write(f"Test Accuracy: {results['accuracy']*100:.2f}%\n")
        f.write(f"Train Samples: {len(train_df)}\n")
        f.write(f"Val Samples: {len(val_df)}\n")
        f.write(f"Test Samples: {len(test_df)}\n")
        f.write(f"Best Val Accuracy: {checkpoint['val_acc']:.2f}%\n")
    
    print(f"\n✓ Results saved to: {output_dir}")
    
    return results

if __name__ == "__main__":
    print("=" * 60)
    print("BASELINE MODELS TRAINING (CPU OPTIMIZED)")
    print("=" * 60)
    print("\nThis will train both models with small subsets for CPU.")
    print("Training time: ~15-30 minutes each\n")
    
    # Train audio model
    audio_results = train_audio_model()
    
    print("\n" + "=" * 60)
    print("AUDIO MODEL COMPLETE. STARTING VISUAL MODEL...")
    print("=" * 60)
    
    # Train visual model
    visual_results = train_visual_model()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nAudio Model Accuracy: {audio_results['accuracy']*100:.2f}%")
    print(f"Visual Model Accuracy: {visual_results['accuracy']*100:.2f}%")
    print(f"\nResults saved in:")
    print(f"- experiments/baseline_audio/")
    print(f"- experiments/baseline_visual/")

    VisualCNN = VisualCNN