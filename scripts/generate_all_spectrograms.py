"""
Generate spectrograms for entire dataset
"""
import sys
from pathlib import Path
import pandas as pd

project_root = Path.cwd()
sys.path.insert(0, str(project_root / "src"))

from data.audio_spectrogram import batch_process_audio

print("="*60)
print("BATCH SPECTROGRAM GENERATION")
print("="*60)

# Load all audio files from splits
splits_dir = project_root / "data" / "splits"
train_df = pd.read_csv(splits_dir / "train_split.csv")
val_df = pd.read_csv(splits_dir / "val_split.csv")
test_df = pd.read_csv(splits_dir / "test_split.csv")

all_audio = list(train_df['file_path_audio']) + list(val_df['file_path_audio']) + list(test_df['file_path_audio'])

print(f"Total audio files: {len(all_audio)}")

# Process first 10 files as sample
output_dir = project_root / "data" / "processed" / "audio_spectrograms"
batch_process_audio(all_audio, output_dir, max_files=10)

print("\n✓ Spectrograms generated for sample files")