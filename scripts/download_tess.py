#!/usr/bin/env python3
"""
Download TESS dataset easily
"""

import os
import requests
import zipfile
from tqdm import tqdm

def download_tess_simple():
    """Download TESS dataset"""
    
    print("="*60)
    print("DOWNLOAD TESS DATASET")
    print("="*60)
    
    target_dir = "data/raw/TESS"
    os.makedirs(target_dir, exist_ok=True)
    
    # Direct download link (from University of Toronto)
    url = "https://tspace.library.utoronto.ca/bitstream/1807/24487/2/TESS%20Toronto%20emotional%20speech%20set%20data.zip"
    
    print(f"Downloading TESS dataset...")
    print(f"URL: {url}")
    print(f"Target: {target_dir}")
    
    try:
        # Download with progress bar
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        zip_path = os.path.join(target_dir, "tess.zip")
        
        with open(zip_path, 'wb') as file, tqdm(
            desc="Downloading",
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(chunk_size=1024):
                size = file.write(data)
                bar.update(size)
        
        print("✓ Download complete!")
        
        # Extract
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(target_dir)
        
        print("✓ Extraction complete!")
        
        # Clean up
        os.remove(zip_path)
        
        # Verify structure
        print("\nVerifying structure...")
        folders = ['OAF_angry', 'OAF_disgust', 'OAF_fear', 'OAF_happy', 
                  'OAF_neutral', 'OAF_ps', 'OAF_sad']
        
        for folder in folders:
            folder_path = os.path.join(target_dir, folder)
            if os.path.exists(folder_path):
                files = [f for f in os.listdir(folder_path) if f.endswith('.wav')]
                print(f"  ✓ {folder}: {len(files)} files")
            else:
                print(f"  ✗ {folder}: Not found")
        
        print("\n✅ TESS download successful!")
        print(f"\nTotal files: ~2800")
        print("Emotions: angry, disgust, fear, happy, neutral, pleasant surprise, sad")
        
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print("\nManual download instructions:")
        print("1. Go to: https://tspace.library.utoronto.ca/handle/1807/24487")
        print("2. Click 'TESS Toronto emotional speech set data.zip'")
        print("3. Save and extract to: data/raw/TESS/")

def main():
    """Main function"""
    download_tess_simple()
    
    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    print("1. After TESS is downloaded, run:")
    print("   python scripts/run_final_fixed.py")
    print("\n2. Or run combined training:")
    print("   python scripts/run_tess_combined.py")

if __name__ == "__main__":
    main()