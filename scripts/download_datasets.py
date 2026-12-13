#!/usr/bin/env python3
"""
Script to download RAVDESS and CREMA-D datasets
"""

import os
import sys
import zipfile
import tarfile
import requests
from tqdm import tqdm
import time

def download_file(url, destination):
    """Download a file with progress bar"""
    print(f"Downloading from: {url}")
    print(f"Saving to: {destination}")
    
    # Use requests to download
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(destination, 'wb') as file:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    file.write(chunk)
                    pbar.update(len(chunk))
    
    return destination

def download_ravdess():
    """Download RAVDESS dataset"""
    print("\n" + "="*60)
    print("RAVDESS Dataset Setup")
    print("="*60)
    
    target_dir = "data/raw/RAVDESS"
    os.makedirs(target_dir, exist_ok=True)
    
    print("RAVDESS is available from Zenodo.")
    print("Please follow these steps:")
    print("1. Go to: https://zenodo.org/record/1188976")
    print("2. Click 'Download' (requires registration)")
    print("3. Download the complete dataset (approx 24.8 GB)")
    print("4. Extract the files to:", target_dir)
    print("\nThe extracted structure should look like:")
    print(f"{target_dir}/")
    print("├── Audio_Speech_Actors_01-24/")
    print("│   ├── Actor_01/")
    print("│   ├── Actor_02/")
    print("│   └── ...")
    print("└── Video_Speech_Actors_01-24/")
    
    # Check if already downloaded
    audio_dir = os.path.join(target_dir, "Audio_Speech_Actors_01-24")
    if os.path.exists(audio_dir) and len(os.listdir(audio_dir)) > 0:
        print(f"\n✓ RAVDESS already exists at {target_dir}")
        return True
    
    print("\n⚠ RAVDESS not found. Please download manually as described above.")
    return False

def download_cremad():
    """Download CREMA-D dataset"""
    print("\n" + "="*60)
    print("CREMA-D Dataset Setup")
    print("="*60)
    
    target_dir = "data/raw/CREMA-D"
    audio_dir = os.path.join(target_dir, "AudioWAV")
    os.makedirs(audio_dir, exist_ok=True)
    
    print("CREMA-D is available from Harvard Dataverse.")
    print("Please follow these steps:")
    print("1. Go to: https://doi.org/10.7910/DVN/EGZQZV")
    print("2. Download 'AudioWAV.zip' (approx 7.4 GB)")
    print("3. Extract the files to:", audio_dir)
    print("\nThe extracted structure should look like:")
    print(f"{target_dir}/")
    print("└── AudioWAV/")
    print("    ├── 1001_IEO_HAP_HI.wav")
    print("    ├── 1001_IEO_HAP_LO.wav")
    print("    └── ... (7442 files)")
    
    # Alternative download options
    print("\nAlternative sources:")
    print("1. Kaggle: https://www.kaggle.com/datasets/ejlok1/cremad")
    print("2. Direct links (may require authentication):")
    print("   - https://data.mendeley.com/datasets/cy7dktv7k3/1")
    
    # Check if already downloaded
    if os.path.exists(audio_dir) and len(os.listdir(audio_dir)) > 100:
        print(f"\n✓ CREMA-D already exists at {audio_dir}")
        return True
    
    print("\n⚠ CREMA-D not found. Please download manually as described above.")
    
    # Optional: Provide a direct download attempt
    print("\nWould you like to try downloading from an alternative source?")
    print("Note: This might not work due to authentication requirements.")
    
    try:
        response = input("Try alternative download? (y/n): ").lower()
        if response == 'y':
            # Try downloading from Mendeley
            print("\nAttempting to download CREMA-D...")
            
            # Note: This URL might change or require authentication
            url = "https://data.mendeley.com/public-files/datasets/cy7dktv7k3/files/6a0c0bdc-bb5e-4e2e-afb4-2c3b46e5c5a0/file_downloaded"
            zip_path = os.path.join(target_dir, "AudioWAV.zip")
            
            # This might fail - it's just an attempt
            download_file(url, zip_path)
            
            # Extract if download succeeded
            if os.path.exists(zip_path):
                print(f"Extracting {zip_path}...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(audio_dir)
                os.remove(zip_path)
                print("✓ Extraction complete!")
                return True
    except Exception as e:
        print(f"Alternative download failed: {e}")
        print("Please download manually.")
    
    return False

def check_dependencies():
    """Check and install required dependencies"""
    print("\n" + "="*60)
    print("Checking Dependencies")
    print("="*60)
    
    required = ['requests', 'tqdm']
    missing = []
    
    for package in required:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package}")
            missing.append(package)
    
    if missing:
        print(f"\nMissing packages: {missing}")
        print("Install with: pip install " + " ".join(missing))
        try:
            response = input("Install now? (y/n): ").lower()
            if response == 'y':
                import subprocess
                subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
                print("✓ Dependencies installed")
        except Exception as e:
            print(f"Installation failed: {e}")
            return False
    
    return True

def create_structure():
    """Create the required directory structure"""
    print("\n" + "="*60)
    print("Creating Directory Structure")
    print("="*60)
    
    directories = [
        "data/raw",
        "data/processed",
        "data/processed/audio_features",
        "data/processed/visual_features", 
        "data/processed/metadata",
        "data/splits",
        "models",
        "configs",
        "experiments",
        "experiments/combined_audio",
        "experiments/baseline_audio",
        "evaluation/results",
        "evaluation/plots",
        "evaluation/reports",
        "evaluation/results/confusion_matrices",
        "evaluation/results/metrics",
        "src/data",
        "src/training",
        "src/models",
        "scripts",
        "notebooks"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created: {directory}/")
    
    print("\n✓ Directory structure created")

def main():
    """Main download function"""
    print("\n" + "="*60)
    print("Multimodal Emotion Recognition - Dataset Setup")
    print("="*60)
    
    # Check dependencies
    if not check_dependencies():
        print("\n⚠ Please install missing dependencies first")
        return
    
    # Create directory structure
    create_structure()
    
    # Download datasets
    print("\n" + "="*60)
    print("Dataset Download Instructions")
    print("="*60)
    
    ravdess_ready = download_ravdess()
    cremad_ready = download_cremad()
    
    print("\n" + "="*60)
    print("Setup Summary")
    print("="*60)
    print(f"RAVDESS: {'✓ READY' if ravdess_ready else '✗ NEEDS DOWNLOAD'}")
    print(f"CREMA-D: {'✓ READY' if cremad_ready else '✗ NEEDS DOWNLOAD'}")
    
    if ravdess_ready and cremad_ready:
        print("\n🎉 All datasets are ready! You can now run:")
        print("python scripts/run_combined_training.py")
    else:
        print("\n📋 Manual Download Required:")
        if not ravdess_ready:
            print("\nFor RAVDESS:")
            print("1. Visit: https://zenodo.org/record/1188976")
            print("2. Download and extract to: data/raw/RAVDESS/")
        
        if not cremad_ready:
            print("\nFor CREMA-D:")
            print("1. Visit: https://doi.org/10.7910/DVN/EGZQZV")
            print("2. Download AudioWAV.zip")
            print("3. Extract to: data/raw/CREMA-D/AudioWAV/")
        
        print("\nAfter downloading, run this script again to verify.")
    
    print("\n" + "="*60)
    print("Quick Test (Optional)")
    print("="*60)
    print("To test with a small subset, you can:")
    print("1. Use only RAVDESS for now")
    print("2. Run: python scripts/run_combined_training.py --test-small")
    print("\nNote: The training script will work with available datasets.")

if __name__ == "__main__":
    main()