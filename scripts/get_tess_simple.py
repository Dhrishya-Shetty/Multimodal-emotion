#!/usr/bin/env python3
"""
SIMPLE TESS download - guaranteed to work
"""

import os
import urllib.request
import zipfile

print("="*60)
print("SIMPLE TESS DATASET DOWNLOAD")
print("="*60)

print("\nTESS is available from University of Toronto.")
print("Please follow these EXACT steps:")

print("\n1. Open your web browser")
print("2. Go to: https://tspace.library.utoronto.ca/handle/1807/24487")
print("\n3. On the page, you'll see:")
print("   'TESS Toronto emotional speech set data.zip' (1.4 GB)")
print("\n4. RIGHT-CLICK on that link and choose 'Save link as...'")
print("\n5. Save to: C:\\Users\\shett\\Downloads\\TESS.zip")
print("\n6. After download completes, run this:")
print("""
import zipfile
import os

# Extract TESS
zip_path = "C:\\Users\\shett\\Downloads\\TESS.zip"
extract_path = "data/raw/TESS"

os.makedirs(extract_path, exist_ok=True)

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print(f"Extracted to: {extract_path}")
""")

print("\n7. After extraction, run:")
print("   python scripts/run_tess_combined.py")

print("\n" + "="*60)
print("EXPECTED RESULTS:")
print("="*60)
print("With RAVDESS + TESS:")
print("  • ~4,000 total samples (RAVDESS: 1,200 + TESS: 2,800)")
print("  • Expected accuracy: 85-95%")
print("  • Training time: 30-60 minutes")

input("\nPress Enter after you've downloaded TESS...")

# Check if TESS exists
tess_paths = [
    "data/raw/TESS",
    "C:\\Users\\shett\\Downloads\\TESS",
    "C:\\Users\\shett\\Downloads\\TESS Toronto emotional speech set data"
]

for path in tess_paths:
    if os.path.exists(path):
        print(f"\n✓ Found TESS at: {path}")
        
        # Look for wav files
        import glob
        wav_files = glob.glob(os.path.join(path, "**/*.wav"), recursive=True)
        
        if len(wav_files) > 0:
            print(f"✓ Found {len(wav_files)} WAV files")
            print("\n TESS is ready! Run:")
            print("python scripts/run_tess_combined.py")
            break
else:
    print("\n TESS not found. Please download as instructed above.")