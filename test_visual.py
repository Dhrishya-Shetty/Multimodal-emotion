import sys
from pathlib import Path
import pandas as pd

project_root = Path.cwd()
sys.path.insert(0, str(project_root / "src"))

from models.baselines.visual_cnn import VisualDataset

# Test with one file
splits_dir = project_root / "data" / "splits"
train_df = pd.read_csv(splits_dir / "train_split.csv").head(1)

print("Testing visual loading...")
dataset = VisualDataset(train_df, max_frames=5)
sample, label = dataset[0]

print(f"✓ Visual loaded successfully!")
print(f"Sample shape: {sample.shape}")
print(f"Label: {label}")