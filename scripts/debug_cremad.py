"""
Debug CREMA-D dataset loading
"""
from pathlib import Path
import os

project_root = Path.cwd()
cremad_audio = project_root / "data" / "raw" / "CREMA-D" / "AudioWAV"
cremad_video = project_root / "data" / "raw" / "CREMA-D" / "VideoFLV"

print("="*60)
print("CREMA-D DEBUGGING")
print("="*60)

# Check if directories exist
print(f"\n1. Checking paths:")
print(f"   Audio path: {cremad_audio}")
print(f"   Exists: {cremad_audio.exists()}")
print(f"   Video path: {cremad_video}")
print(f"   Exists: {cremad_video.exists()}")

# List contents if exists
if cremad_audio.exists():
    print(f"\n2. Audio directory contents (first 10 files):")
    audio_files = list(cremad_audio.glob("*"))
    print(f"   Total files: {len(audio_files)}")
    for i, f in enumerate(audio_files[:10]):
        print(f"   {i+1}. {f.name} (Size: {f.stat().st_size / 1024:.1f} KB)")
    
    # Check file extensions
    extensions = set()
    for f in audio_files:
        extensions.add(f.suffix.lower())
    print(f"\n   File extensions found: {extensions}")
    
    # Check filename pattern
    print(f"\n3. Checking filename pattern:")
    sample_files = audio_files[:5]
    for f in sample_files:
        parts = f.stem.split('_')
        print(f"   {f.name} -> parts: {parts}")
        if len(parts) >= 3:
            print(f"      Emotion code: {parts[2]}")
else:
    print(f"\n❌ Audio directory not found at: {cremad_audio}")
    print("   Please check your CREMA-D folder structure")

if cremad_video.exists():
    print(f"\n4. Video directory contents (first 10 files):")
    video_files = list(cremad_video.glob("*"))
    print(f"   Total files: {len(video_files)}")
    for i, f in enumerate(video_files[:10]):
        print(f"   {i+1}. {f.name}")
else:
    print(f"\n⚠ Video directory not found: {cremad_video}")
    print("   Will use audio-only for CREMA-D")

# Check alternative paths
print(f"\n5. Checking alternative paths:")
alt_paths = [
    project_root / "data" / "raw" / "CREMA-D",
    project_root / "data" / "raw" / "CREMA-D_minimal",
    project_root / "data" / "raw" / "CREMA-D" / "Audio",
    project_root / "data" / "raw" / "CREMA-D" / "audio",
]

for alt in alt_paths:
    if alt.exists():
        print(f"   ✓ Found: {alt}")
        # List contents
        for item in alt.iterdir():
            if item.is_dir():
                print(f"      - {item.name}/ ({len(list(item.glob('*')))} files)")
            else:
                print(f"      - {item.name}")
    else:
        print(f"   ✗ Not found: {alt}")

# Test loading one file
if cremad_audio.exists():
    audio_files = list(cremad_audio.glob("*.wav"))
    if audio_files:
        print(f"\n6. Testing load of first file:")
        test_file = audio_files[0]
        print(f"   File: {test_file.name}")
        
        try:
            import librosa
            import numpy as np
            audio, sr = librosa.load(test_file, sr=16000, duration=2.0)
            print(f"   ✓ Successfully loaded: shape={audio.shape}, sr={sr}")
        except Exception as e:
            print(f"   ❌ Failed to load: {e}")
    else:
        print("\n   No .wav files found! Check file extensions.")