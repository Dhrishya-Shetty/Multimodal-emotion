#!/usr/bin/env python3
"""
Find working CREMA-D files
"""

import os
import librosa
import shutil
from tqdm import tqdm

def find_working_files():
    """Find and copy working CREMA-D files"""
    
    source_dir = "data/raw/CREMA-D/AudioWAV"
    target_dir = "data/raw/CREMA-D_working/AudioWAV"
    
    os.makedirs(target_dir, exist_ok=True)
    
    if not os.path.exists(source_dir):
        print(f"Source directory not found: {source_dir}")
        return
    
    files = [f for f in os.listdir(source_dir) if f.endswith('.wav')]
    print(f"Checking {len(files)} files...")
    
    working_files = []
    
    for filename in tqdm(files, desc="Checking files"):
        filepath = os.path.join(source_dir, filename)
        
        try:
            # Quick test - load first 0.1 seconds
            audio, sr = librosa.load(filepath, sr=None, duration=0.1)
            if len(audio) > 100:  # Has some data
                working_files.append(filename)
                # Copy to working directory
                shutil.copy2(filepath, os.path.join(target_dir, filename))
        except:
            continue
    
    print(f"\n✅ Found {len(working_files)} working files")
    print(f"Copied to: {target_dir}")
    
    # Create a text file with working filenames
    with open('working_cremad_files.txt', 'w') as f:
        for filename in working_files:
            f.write(f"{filename}\n")
    
    return working_files

if __name__ == "__main__":
    find_working_files()