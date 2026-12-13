# Save as test_audio.py
import sys
from pathlib import Path
import pandas as pd

project_root = Path.cwd()
sys.path.insert(0, str(project_root / "src"))

from models.baselines.audio_cnn import AudioDataset

# Test with one file
splits_dir = project_root / "data" / "splits"
train_df = pd.read_csv(splits_dir / "train_split.csv").head(1)

print("Testing audio loading...")
dataset = AudioDataset(train_df)
sample, label = dataset[0]

print(f"✓ Audio loaded successfully!")
print(f"Sample shape: {sample.shape}")
print(f"Label: {label}")