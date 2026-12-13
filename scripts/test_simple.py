#!/usr/bin/env python3
"""
Simple test to verify the pipeline works
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

def test_minimal():
    """Test with minimal synthetic data"""
    print("Creating minimal test data...")
    
    # Create synthetic data
    n_samples = 20
    seq_len = 100
    n_features = 39
    n_classes = 6
    
    # Create features (all same length)
    features = [np.random.randn(seq_len, n_features).astype(np.float32) for _ in range(n_samples)]
    labels = list(range(n_samples % n_classes)) * (n_samples // (n_samples % n_classes))
    labels = labels[:n_samples]
    
    # Create emotion labels (match length)
    emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad']
    emotion_labels = [emotions[i % len(emotions)] for i in range(n_samples)]
    
    # Create dataset labels (match length)
    dataset_labels = ['ravdess'] * (n_samples // 2) + ['cremad'] * (n_samples // 2)
    if len(dataset_labels) < n_samples:
        dataset_labels += ['cremad'] * (n_samples - len(dataset_labels))
    
    # Create audio data (match length)
    audio_data = [np.zeros(48000, dtype=np.float32) for _ in range(n_samples)]
    
    # Create DataFrame
    df = pd.DataFrame({
        'features': features,
        'label': labels,
        'emotion_std': emotion_labels,
        'dataset': dataset_labels,
        'audio': audio_data
    })
    
    print(f"Created DataFrame with {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Feature shape: {df['features'].iloc[0].shape}")
    
    # Test DataLoader
    print("\nTesting DataLoader...")
    
    from src.training.combined_trainer import AudioEmotionDataset
    
    dataset = AudioEmotionDataset(df)
    print(f"Dataset length: {len(dataset)}")
    
    # Test one batch
    feature, label = dataset[0]
    print(f"Feature tensor shape: {feature.shape}")
    print(f"Label: {label}")
    
    # Test DataLoader
    from torch.utils.data import DataLoader
    
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch_features, batch_labels = next(iter(dataloader))
    print(f"Batch features shape: {batch_features.shape}")
    print(f"Batch labels shape: {batch_labels.shape}")
    
    # Test model
    print("\nTesting model...")
    from src.training.combined_trainer import LSTMModel
    
    model = LSTMModel(
        input_dim=n_features,
        hidden_dim=64,
        num_layers=1,
        num_classes=n_classes,
        dropout=0.3
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    with torch.no_grad():
        output = model(batch_features)
        print(f"Model output shape: {output.shape}")
    
    print("\n✅ All tests passed!")
    return True

def test_real_data_loading():
    """Test loading real data files"""
    print("\n" + "="*60)
    print("Testing real data loading...")
    print("="*60)
    
    # Test RAVDESS loader
    print("\n1. Testing RAVDESS loader...")
    try:
        from src.data.ravdess_loader import RAVDESSLoader
        
        loader = RAVDESSLoader("data/raw/RAVDESS")
        # Load just 2 samples for testing
        print("   Loading 2 RAVDESS files...")
        
        # Count available files first
        audio_dir = "data/raw/RAVDESS/Audio_Speech_Actors_01-24"
        if os.path.exists(audio_dir):
            actor_folders = [d for d in os.listdir(audio_dir) 
                           if os.path.isdir(os.path.join(audio_dir, d))]
            
            if actor_folders:
                # Load from first actor
                actor_path = os.path.join(audio_dir, actor_folders[0])
                wav_files = [f for f in os.listdir(actor_path) if f.endswith('.wav')][:2]
                
                if wav_files:
                    print(f"   Found {len(wav_files)} WAV files in {actor_folders[0]}")
                    
                    # Test loading one file
                    test_file = os.path.join(actor_path, wav_files[0])
                    import librosa
                    audio, sr = librosa.load(test_file, sr=16000, duration=1.0)
                    print(f"   ✓ Loaded audio: {audio.shape}, SR: {sr}")
                else:
                    print("   No WAV files found")
            else:
                print("   No actor folders found")
        else:
            print(f"   Audio directory not found: {audio_dir}")
            
    except Exception as e:
        print(f"   ✗ RAVDESS loader error: {e}")
    
    # Test CREMA-D loader
    print("\n2. Testing CREMA-D loader...")
    try:
        from src.data.cremad_loader import CREMADLoader
        
        loader = CREMADLoader("data/raw/CREMA-D")
        # Load just 2 samples for testing
        print("   Loading 2 CREMA-D files...")
        
        audio_dir = "data/raw/CREMA-D/AudioWAV"
        if os.path.exists(audio_dir):
            wav_files = [f for f in os.listdir(audio_dir) if f.endswith('.wav')][:2]
            
            if wav_files:
                print(f"   Found {len(wav_files)} WAV files")
                
                # Test loading one file
                test_file = os.path.join(audio_dir, wav_files[0])
                import librosa
                audio, sr = librosa.load(test_file, sr=16000, duration=1.0)
                print(f"   ✓ Loaded audio: {audio.shape}, SR: {sr}")
            else:
                print("   No WAV files found")
        else:
            print(f"   Audio directory not found: {audio_dir}")
            
    except Exception as e:
        print(f"   ✗ CREMA-D loader error: {e}")

def main():
    """Main test function"""
    print("=" * 60)
    print("Simple Pipeline Test")
    print("=" * 60)
    
    try:
        # Test 1: Minimal synthetic data
        test_minimal()
        
        # Test 2: Real data loading
        test_real_data_loading()
        
        print("\n" + "=" * 60)
        print("✅ All tests completed!")
        print("=" * 60)
        
        print("\nNext steps:")
        print("1. If tests passed, run a small real training:")
        print("   python scripts/run_simple_training.py")
        print("\n2. Or run the full pipeline:")
        print("   python scripts/run_combined_training.py")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()