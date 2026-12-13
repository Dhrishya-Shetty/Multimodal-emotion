# Save as test_multimodal.py
import sys
from pathlib import Path
import pandas as pd

project_root = Path.cwd()
sys.path.insert(0, str(project_root / "src"))

from models.transformers.multimodal_transformer import MultimodalDataset

# Test with one sample
splits_dir = project_root / "data" / "splits"
train_df = pd.read_csv(splits_dir / "train_split.csv").head(1)

print("Testing multimodal dataset...")
dataset = MultimodalDataset(train_df, max_frames=5)
sample = dataset[0]

print(f"✓ Multimodal dataset working!")
print(f"Audio shape: {sample['audio'].shape}")
print(f"Visual shape: {sample['visual'].shape}")
print(f"Label: {sample['label']}")