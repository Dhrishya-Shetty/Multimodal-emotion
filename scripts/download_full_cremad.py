#!/usr/bin/env python3
"""
Download full CREMA-D dataset properly
"""

import os
import sys
import zipfile
import requests
from tqdm import tqdm

def download_kaggle_cremad():
    """Download CREMA-D using Kaggle API"""
    print("Downloading CREMA-D via Kaggle...")
    
    try:
        import kaggle
        
        # Kaggle dataset ID
        dataset = "ejlok1/cremad"
        target_dir = "data/raw/CREMA-D_full"
        
        print(f"Downloading {dataset} to {target_dir}...")
        
        # Download
        kaggle.api.dataset_download_files(
            dataset, 
            path=target_dir,
            unzip=True
        )
        
        print("✓ Download complete!")
        
        # Verify
        audio_dir = os.path.join(target_dir, "AudioWAV")
        if os.path.exists(audio_dir):
            files = [f for f in os.listdir(audio_dir) if f.endswith('.wav')]
            print(f"✓ Found {len(files)} WAV files")
            
            # Test first few files
            import librosa
            valid_count = 0
            for filename in files[:5]:
                filepath = os.path.join(audio_dir, filename)
                try:
                    audio, sr = librosa.load(filepath, sr=None, duration=0.1)
                    if len(audio) > 100:
                        valid_count += 1
                except:
                    pass
            
            if valid_count >= 3:
                print("✓ Files are readable!")
                return True
            else:
                print("⚠ Some files may be corrupted")
                return False
        
    except Exception as e:
        print(f"✗ Kaggle download failed: {e}")
        return False

def download_manual_instructions():
    """Provide manual download instructions"""
    print("\n" + "="*60)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("="*60)
    
    print("\nOption 1: Kaggle (Recommended)")
    print("1. Go to: https://www.kaggle.com/datasets/ejlok1/cremad")
    print("2. Click 'Download' (requires Kaggle account)")
    print("3. Extract cremad.zip to: data/raw/CREMA-D_full/")
    
    print("\nOption 2: GitHub")
    print("1. Go to: https://github.com/CheyneyComputerScience/CREMA-D")
    print("2. Click 'Code' → 'Download ZIP'")
    print("3. Extract and copy AudioWAV folder to: data/raw/CREMA-D_full/AudioWAV/")
    
    print("\nOption 3: Google Drive Mirror")
    print("1. https://drive.google.com/drive/folders/1W2-ZKqF4qgH5MZ5H-MNFzJHEpQHvCkR9")
    print("2. Download AudioWAV.zip")
    print("3. Extract to: data/raw/CREMA-D_full/")
    
    print("\nAfter downloading, run:")
    print("python scripts/verify_cremad_full.py")

def main():
    """Main download function"""
    print("="*60)
    print("CREMA-D FULL DATASET DOWNLOAD")
    print("="*60)
    
    # Try Kaggle first
    print("\nAttempting Kaggle download...")
    try:
        import kaggle
        success = download_kaggle_cremad()
        if success:
            print("\n✅ CREMA-D downloaded successfully!")
            print("\nNow run: python scripts/run_final_combined.py")
            return
    except ImportError:
        print("Kaggle not installed")
    
    # If Kaggle fails, show manual instructions
    print("\nKaggle download not available or failed")
    download_manual_instructions()

if __name__ == "__main__":
    main()