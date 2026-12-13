"""
Simple training script for baseline models
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

print("=" * 60)
print("SIMPLE BASELINE MODELS TRAINING")
print("=" * 60)
print("\nTraining Audio Model first...")

# Train audio model
from models.baselines.audio_cnn import main as train_audio
audio_results = train_audio()

print("\n" + "=" * 60)
print("AUDIO MODEL COMPLETE")
print("=" * 60)
print(f"\nAudio Model Accuracy: {audio_results['accuracy']*100:.2f}%")

print("\n" + "=" * 60)
print("TRAINING VISUAL MODEL...")
print("=" * 60)

# Train visual model
from models.baselines.visual_cnn import main as train_visual
visual_results = train_visual()

print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
print(f"\nAudio Model Accuracy: {audio_results['accuracy']*100:.2f}%")
print(f"Visual Model Accuracy: {visual_results['accuracy']*100:.2f}%")
print(f"\nResults saved in:")
print(f"- experiments/baseline_audio/")
print(f"- experiments/baseline_visual/")