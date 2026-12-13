#!/usr/bin/env python3
"""
Check CREMA-D files and fix if possible
"""

import os
import sys
import librosa
import soundfile as sf

def check_cremad_files():
    """Check CREMA-D file formats"""
    
    cremad_dir = "data/raw/CREMA-D/AudioWAV"
    if not os.path.exists(cremad_dir):
        print(f"CREMA-D directory not found: {cremad_dir}")
        return
    
    files = [f for f in os.listdir(cremad_dir) if f.endswith('.wav')]
    print(f"Found {len(files)} WAV files in CREMA-D")
    
    # Check first 10 files
    print("\nChecking first 10 files...")
    valid_count = 0
    invalid_files = []
    
    for i, filename in enumerate(files[:10]):
        filepath = os.path.join(cremad_dir, filename)
        
        print(f"\n{i+1}. {filename}:")
        
        # Try librosa
        try:
            audio, sr = librosa.load(filepath, sr=None, duration=0.1)
            print(f"  ✓ librosa: {audio.shape}, SR: {sr}")
            valid_count += 1
        except Exception as e:
            print(f"  ✗ librosa: {e}")
        
        # Try soundfile
        try:
            audio, sr = sf.read(filepath)
            print(f"  ✓ soundfile: {audio.shape}, SR: {sr}")
        except Exception as e:
            print(f"  ✗ soundfile: {e}")
            invalid_files.append(filename)
    
    print(f"\nSummary:")
    print(f"  Valid files: {valid_count}/10")
    print(f"  Invalid files: {len(invalid_files)}")
    
    if invalid_files:
        print("\nInvalid files:")
        for f in invalid_files:
            print(f"  - {f}")
        
        print("\nPossible solutions:")
        print("1. Re-download CREMA-D from official source")
        print("2. Use librosa with different parameters")
        print("3. Convert files to standard WAV format")
    
    return valid_count

def try_fix_with_librosa():
    """Try loading with librosa only"""
    print("\n" + "="*50)
    print("Trying librosa-only loading...")
    print("="*50)
    
    cremad_dir = "data/raw/CREMA-D/AudioWAV"
    files = [f for f in os.listdir(cremad_dir) if f.endswith('.wav')][:5]
    
    for filename in files:
        filepath = os.path.join(cremad_dir, filename)
        
        print(f"\n{filename}:")
        try:
            # Try different librosa parameters
            audio, sr = librosa.load(filepath, sr=16000, mono=True, duration=1.0)
            print(f"  ✓ Loaded with librosa: {len(audio)} samples, {sr} Hz")
            
            # Check if it's a proper audio file
            if len(audio) > 1000 and max(abs(audio)) > 0.01:
                print(f"  ✓ Seems valid (max amplitude: {max(abs(audio)):.3f})")
            else:
                print(f"  ⚠ Suspicious (max amplitude: {max(abs(audio)):.3f})")
                
        except Exception as e:
            print(f"  ✗ Failed: {e}")

if __name__ == "__main__":
    print("CREMA-D Diagnostic Tool")
    print("="*50)
    
    valid = check_cremad_files()
    
    if valid < 5:
        print("\n" + "="*50)
        print("Most files seem corrupted. Trying alternative approach...")
        print("="*50)
        try_fix_with_librosa()
        
        print("\n" + "="*50)
        print("RECOMMENDATION:")
        print("Use RAVDESS-only for now. Re-download CREMA-D later.")
        print("Run: python scripts/run_ravdess_only.py")