"""
Diagnose if data is loading correctly
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import librosa
import torch

print("="*60)
print("DATA DIAGNOSIS")
print("="*60)

project_root = Path.cwd()
splits_dir = project_root / "data" / "splits"

# Load a sample RAVDESS file
train_df = pd.read_csv(splits_dir / "train_split.csv")
sample_audio = train_df.iloc[0]['file_path_audio']
sample_video = train_df.iloc[0]['file_path_video']

print(f"\n1. Testing RAVDESS audio: {Path(sample_audio).name}")
try:
    audio, sr = librosa.load(sample_audio, sr=16000, duration=2.5)
    print(f"   ✓ Loaded: shape={audio.shape}, sr={sr}")
    print(f"   ✓ Mean={audio.mean():.4f}, Std={audio.std():.4f}")
    
    mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=40)
    print(f"   ✓ MFCC shape: {mfcc.shape}")
    print(f"   ✓ MFCC mean={mfcc.mean():.4f}, std={mfcc.std():.4f}")
except Exception as e:
    print(f"   ✗ Error: {e}")

print(f"\n2. Testing RAVDESS video: {Path(sample_video).name}")
import cv2
cap = cv2.VideoCapture(sample_video)
if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f"   ✓ Video loaded: shape={frame.shape}")
    else:
        print("   ✗ Cannot read frame")
    cap.release()
else:
    print("   ✗ Cannot open video")

# Test CREMA-D
print(f"\n3. Testing CREMA-D...")
cremad_audio = project_root / "data" / "raw" / "CREMA-D" / "AudioWAV"
cremad_files = list(cremad_audio.glob("*.wav"))
if cremad_files:
    test_cremad = cremad_files[0]
    print(f"   File: {test_cremad.name}")
    try:
        audio, sr = librosa.load(test_cremad, sr=16000, duration=2.5)
        print(f"   ✓ Loaded: shape={audio.shape}")
        mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=40)
        print(f"   ✓ MFCC mean={mfcc.mean():.4f}, std={mfcc.std():.4f}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
else:
    print("   ✗ No CREMA-D files found")

print("\n" + "="*60)
print("DIAGNOSIS COMPLETE")
print("="*60)