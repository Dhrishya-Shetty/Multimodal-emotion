#!/usr/bin/env python3
"""
Quick test to check CREMA-D files
"""

import os
import librosa
import numpy as np

def test_cremad_files():
    """Test CREMA-D file readability"""
    
    print("Testing CREMA-D files...")
    
    # Try different locations
    locations = [
        "data/raw/CREMA-D/AudioWAV",
        "data/raw/CREMA-D/AudioWAV_fixed",
        "data/raw/CREMA-D_working/AudioWAV"
    ]
    
    for location in locations:
        if os.path.exists(location):
            print(f"\nChecking: {location}")
            files = [f for f in os.listdir(location) if f.endswith('.wav')][:10]
            
            if len(files) == 0:
                print("  No WAV files found")
                continue
            
            working = 0
            for filename in files:
                filepath = os.path.join(location, filename)
                try:
                    audio, sr = librosa.load(filepath, sr=None, duration=0.5)
                    if len(audio) > 1000:
                        working += 1
                        print(f"  ✓ {filename}: {len(audio)} samples")
                    else:
                        print(f"  ⚠ {filename}: Too short")
                except Exception as e:
                    print(f"  ✗ {filename}: {str(e)[:50]}")
            
            print(f"\n  Working files: {working}/{len(files)}")
            
            if working >= 5:
                print(f"  ✅ {location} is usable!")
                return location
    
    print("\n❌ No usable CREMA-D location found")
    return None

def create_minimal_cremad():
    """Create minimal working CREMA-D subset"""
    
    print("\nCreating minimal CREMA-D subset...")
    
    source = "data/raw/CREMA-D/AudioWAV"
    target = "data/raw/CREMA-D_minimal/AudioWAV"
    
    os.makedirs(target, exist_ok=True)
    
    if not os.path.exists(source):
        print(f"Source not found: {source}")
        return None
    
    files = [f for f in os.listdir(source) if f.endswith('.wav')]
    
    working_files = []
    
    for filename in files[:100]:  # Test first 100
        filepath = os.path.join(source, filename)
        
        try:
            # Try to read
            with open(filepath, 'rb') as f:
                data = f.read(1000)
            
            # Simple copy for testing
            import shutil
            shutil.copy2(filepath, os.path.join(target, filename))
            working_files.append(filename)
            
            if len(working_files) >= 20:
                break
                
        except:
            continue
    
    print(f"Created minimal set with {len(working_files)} files")
    return target if len(working_files) > 0 else None

if __name__ == "__main__":
    location = test_cremad_files()
    
    if location is None:
        print("\nTrying to create minimal subset...")
        location = create_minimal_cremad()
    
    if location:
        print(f"\n✅ Use this path in training scripts:")
        print(f"   cremad_dir = \"{location}\"")
    else:
        print("\n❌ CREMA-D needs to be re-downloaded")
        print("\nDownload from:")
        print("1. https://github.com/CheyneyComputerScience/CREMA-D")
        print("2. Or: https://www.kaggle.com/datasets/ejlok1/cremad")