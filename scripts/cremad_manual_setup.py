#!/usr/bin/env python3
"""
Simple setup for CREMA-D manual download
"""

import os
import shutil

def setup_cremad_manual():
    """Guide for manual CREMA-D setup"""
    
    print("="*60)
    print("CREMA-D MANUAL SETUP GUIDE")
    print("="*60)
    
    # Check what we already have
    locations = [
        "data/raw/CREMA-D/AudioWAV",
        "data/raw/CREMA-D_minimal/AudioWAV",
        "data/raw/CREMA-D/AudioWAV_fixed"
    ]
    
    existing_files = 0
    for location in locations:
        if os.path.exists(location):
            files = [f for f in os.listdir(location) if f.endswith('.wav')]
            print(f"📍 {location}: {len(files)} files")
            existing_files += len(files)
    
    if existing_files > 0:
        print(f"\n✅ You already have {existing_files} CREMA-D files")
        print("You can run combined training now!")
        print("\nRun: python scripts/run_final_combined.py")
        
        # Copy minimal set to main location for easier access
        minimal_dir = "data/raw/CREMA-D_minimal/AudioWAV"
        main_dir = "data/raw/CREMA-D/AudioWAV"
        
        if os.path.exists(minimal_dir) and not os.path.exists(main_dir):
            print("\n📁 Setting up CREMA-D directory...")
            os.makedirs(os.path.dirname(main_dir), exist_ok=True)
            shutil.copytree(minimal_dir, main_dir)
            print(f"✓ Copied minimal set to: {main_dir}")
    
    else:
        print("\n❌ No CREMA-D files found")
    
    print("\n" + "="*60)
    print("TO GET FULL CREMA-D (7442 files):")
    print("="*60)
    
    print("\n📥 EASIEST METHOD - Direct Download:")
    print("1. Open this link in browser:")
    print("   https://drive.google.com/drive/folders/1W2-ZKqF4qgH5MZ5H-MNFzJHEpQHvCkR9")
    print("2. Download 'AudioWAV.zip' (7.4 GB)")
    print("3. Extract to: data/raw/CREMA-D/AudioWAV/")
    
    print("\n📥 ALTERNATIVE - Kaggle:")
    print("1. Create account at: https://www.kaggle.com")
    print("2. Go to: https://www.kaggle.com/datasets/ejlok1/cremad")
    print("3. Click 'Download'")
    print("4. Extract to: data/raw/CREMA-D/AudioWAV/")
    
    print("\n📥 ALTERNATIVE - GitHub:")
    print("1. Go to: https://github.com/CheyneyComputerScience/CREMA-D")
    print("2. Click 'Code' → 'Download ZIP'")
    print("3. Extract and copy 'AudioWAV' folder to data/raw/CREMA-D/")
    
    print("\n" + "="*60)
    print("AFTER DOWNLOADING:")
    print("="*60)
    print("1. Verify files: python scripts/test_cremad_quick.py")
    print("2. Run training: python scripts/run_final_combined.py")
    
    # Create directory structure
    os.makedirs("data/raw/CREMA-D", exist_ok=True)
    os.makedirs("data/raw/CREMA-D_minimal", exist_ok=True)
    
    return existing_files

