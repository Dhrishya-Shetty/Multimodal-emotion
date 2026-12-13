#!/usr/bin/env python3
"""
Fix problematic audio files in CREMA-D
"""

import os
import sys
from pydub import AudioSegment
import warnings
warnings.filterwarnings('ignore')

def fix_problematic_files():
    """Find and fix problematic audio files"""
    
    cremad_dir = "data/raw/CREMA-D/AudioWAV"
    if not os.path.exists(cremad_dir):
        print(f"CREMA-D directory not found: {cremad_dir}")
        return
    
    # Known problematic file
    problematic = "1071_TAI_SAD_XX.wav"
    filepath = os.path.join(cremad_dir, problematic)
    
    if os.path.exists(filepath):
        print(f"Found problematic file: {problematic}")
        print("Attempting to fix...")
        
        try:
            # Try to read with pydub
            audio = AudioSegment.from_file(filepath)
            
            # Export as proper WAV
            fixed_path = filepath.replace('.wav', '_fixed.wav')
            audio.export(fixed_path, format='wav')
            
            # Replace original
            os.remove(filepath)
            os.rename(fixed_path, filepath)
            
            print(f"✓ Fixed {problematic}")
            
        except Exception as e:
            print(f"✗ Could not fix {problematic}: {e}")
            print("Deleting problematic file...")
            os.remove(filepath)
            print(f"✓ Deleted {problematic}")
    
    # Check for other problematic files
    print("\nChecking for other problematic files...")
    all_files = [f for f in os.listdir(cremad_dir) if f.endswith('.wav')]
    problematic_count = 0
    
    for filename in all_files[:100]:  # Check first 100
        filepath = os.path.join(cremad_dir, filename)
        
        try:
            # Quick test
            audio = AudioSegment.from_file(filepath)
            if len(audio) < 100:  # Too short
                print(f"  Warning: {filename} is very short ({len(audio)}ms)")
                problematic_count += 1
        except:
            print(f"  Error: {filename} cannot be read")
            problematic_count += 1
    
    if problematic_count == 0:
        print("✓ All checked files are valid")
    else:
        print(f"⚠ Found {problematic_count} potentially problematic files")

if __name__ == "__main__":
    fix_problematic_files()