"""
Quick test script to generate spectrograms
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path.cwd()
sys.path.insert(0, str(project_root / "src"))

from data.audio_spectrogram import process_audio_file, SpectrogramVisualizer
import pandas as pd

print("="*60)
print("AUDIO SPECTROGRAM GENERATION TEST")
print("="*60)

# Find a sample audio file
splits_dir = project_root / "data" / "splits"
if splits_dir.exists():
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    if len(train_df) > 0:
        sample_audio = train_df.iloc[0]['file_path_audio']
        print(f"Sample audio: {sample_audio}")
        
        # Process and visualize
        features = process_audio_file(
            sample_audio,
            output_dir="evaluation/results/audio_analysis",
            visualize=True
        )
        
        print("\n✓ Spectrogram generation complete!")
        print("Check evaluation/results/audio_analysis/ for saved images")
    else:
        print("No audio files found in splits")
else:
    print("Splits directory not found. Run extract_metadata.py first")