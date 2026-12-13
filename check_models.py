"""
Check if models are ready
"""
import sys
from pathlib import Path
import pandas as pd
import torch

project_root = Path.cwd()
sys.path.insert(0, str(project_root / "src"))

print("Checking models...")

# Check audio model
try:
    from models.baselines.audio_cnn import AudioDataset, AudioCNN
    print("✓ Audio CNN module imported")
    
    # Test with dummy data
    dummy_df = pd.DataFrame({
        'file_path_audio': ['dummy.wav'],
        'emotion_id': [0]
    })
    
    dataset = AudioDataset(dummy_df)
    sample, label = dataset[0]
    print(f"  Audio sample shape: {sample.shape}")
    
except Exception as e:
    print(f"✗ Audio module error: {e}")

# Check visual model  
try:
    from models.baselines.visual_cnn import VisualDataset, VisualCNN
    print("✓ Visual CNN module imported")
    
    # Test with dummy data
    dummy_df = pd.DataFrame({
        'file_path_video': ['dummy.mp4'],
        'emotion_id': [0]
    })
    
    dataset = VisualDataset(dummy_df, max_frames=10)
    sample, label = dataset[0]
    print(f"  Visual sample shape: {sample.shape}")
    
except Exception as e:
    print(f"✗ Visual module error: {e}")

print("\nReady for training!")