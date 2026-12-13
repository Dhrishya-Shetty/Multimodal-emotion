#!/usr/bin/env python3
"""
Test script to verify the pipeline works
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

def test_imports():
    """Test if all required imports work"""
    print("Testing imports...")
    
    try:
        import numpy as np
        import pandas as pd
        import librosa
        import torch
        import sklearn
        print("✓ Basic imports successful")
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    
    try:
        from src.data.ravdess_loader import RAVDESSLoader
        from src.data.cremad_loader import CREMADLoader
        print("✓ Dataset loaders imported")
    except ImportError as e:
        print(f"✗ Data loader import error: {e}")
        print("Make sure the files exist in src/data/")
        return False
    
    return True

def test_data_loading():
    """Test if data can be loaded"""
    print("\nTesting data loading...")
    
    # Test RAVDESS
    ravdess_path = "data/raw/RAVDESS"
    if os.path.exists(ravdess_path):
        print(f"RAVDESS path exists: {ravdess_path}")
        
        # Check audio files
        audio_dir = os.path.join(ravdess_path, "Audio_Speech_Actors_01-24")
        if os.path.exists(audio_dir):
            actor_folders = [d for d in os.listdir(audio_dir) 
                           if os.path.isdir(os.path.join(audio_dir, d))]
            print(f"Found {len(actor_folders)} actor folders in RAVDESS")
            
            # Count wav files
            wav_count = 0
            for actor in actor_folders[:3]:  # Check first 3 actors
                actor_path = os.path.join(audio_dir, actor)
                if os.path.exists(actor_path):
                    wav_files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
                    wav_count += len(wav_files)
            
            print(f"Sample check: Found ~{wav_count} wav files in first 3 actors")
        else:
            print(f"✗ RAVDESS audio directory not found: {audio_dir}")
    else:
        print(f"✗ RAVDESS path not found: {ravdess_path}")
    
    # Test CREMA-D
    cremad_path = "data/raw/CREMA-D"
    if os.path.exists(cremad_path):
        print(f"\nCREMA-D path exists: {cremad_path}")
        
        # Check audio files
        audio_dir = os.path.join(cremad_path, "AudioWAV")
        if os.path.exists(audio_dir):
            wav_files = [f for f in os.listdir(audio_dir) if f.endswith('.wav')]
            print(f"Found {len(wav_files)} wav files in CREMA-D")
            
            if len(wav_files) > 0:
                # Try to load one file
                try:
                    import librosa
                    test_file = os.path.join(audio_dir, wav_files[0])
                    audio, sr = librosa.load(test_file, sr=None, duration=1.0)
                    print(f"✓ Can load audio files: {test_file}")
                    print(f"  Sample rate: {sr}, Duration: {len(audio)/sr:.2f}s")
                except Exception as e:
                    print(f"✗ Error loading audio file: {e}")
        else:
            print(f"✗ CREMA-D audio directory not found: {audio_dir}")
    else:
        print(f"✗ CREMA-D path not found: {cremad_path}")
    
    return True

def create_test_config():
    """Create a test configuration file"""
    test_config = {
        'data': {
            'ravdess': {'path': 'data/raw/RAVDESS'},
            'cremad': {'path': 'data/raw/CREMA-D'}
        },
        'model': {
            'type': 'lstm',
            'hidden_dim': 64,
            'num_layers': 1,
            'dropout': 0.2
        },
        'training': {
            'n_folds': 2,
            'test_size': 0.3,
            'batch_size': 8,
            'epochs': 3,
            'learning_rate': 0.001,
            'weight_decay': 1e-5,
            'patience': 2
        }
    }
    
    import yaml
    os.makedirs('configs', exist_ok=True)
    with open('configs/test_config.yaml', 'w') as f:
        yaml.dump(test_config, f, default_flow_style=False)
    
    print("\n✓ Created test_config.yaml")
    return test_config

def main():
    """Main test function"""
    print("=" * 60)
    print("Pipeline Test Script")
    print("=" * 60)
    
    # Test imports
    if not test_imports():
        print("\n✗ Import test failed. Please install missing packages.")
        return
    
    # Test data loading
    test_data_loading()
    
    # Create test config
    create_test_config()
    
    print("\n" + "=" * 60)
    print("Next Steps:")
    print("=" * 60)
    print("1. Run quick test:")
    print("   python scripts/run_combined_training.py --config configs/test_config.yaml")
    print("\n2. If test succeeds, run full training:")
    print("   python scripts/run_combined_training.py")
    print("\n3. Monitor training in evaluation/plots/ folder")
    
    # Quick check for CUDA
    try:
        import torch
        if torch.cuda.is_available():
            print(f"\n✓ CUDA is available! Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("\nℹ CUDA not available, will use CPU (training will be slower)")
    except:
        print("\nℹ Could not check CUDA availability")

if __name__ == "__main__":
    main()