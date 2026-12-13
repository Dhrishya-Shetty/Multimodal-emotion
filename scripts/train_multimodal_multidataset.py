"""
Main script to train multimodal transformer on RAVDESS + TESS + CREMA-D (with video)
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

print("="*70)
print("MULTIMODAL EMOTION RECOGNITION")
print("RAVDESS + TESS + CREMA-D (with Video)")
print("="*70)

from models.transformers.multimodal_transformer_multidataset import train_multimodal_multidataset

accuracy = train_multimodal_multidataset()

print("\n" + "="*70)
print("✅ TRAINING COMPLETE!")
print(f"📊 Final Accuracy: {accuracy:.2f}%")
print("="*70)