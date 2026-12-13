# Save as test_fix.py
import sys
from pathlib import Path

project_root = Path.cwd()
sys.path.insert(0, str(project_root / "src"))

from data.utils import RAVDESSMetadata

print("Testing updated find_audio_video_pairs method...")

# Create small test dataset
data_root = project_root / "data" / "raw" / "RAVDESS"
metadata_df = RAVDESSMetadata.create_metadata_df(data_root)

print(f"\nTotal files: {len(metadata_df)}")

# Test the fixed method
paired_df = RAVDESSMetadata.find_audio_video_pairs(metadata_df)

print(f"\nPairs found: {len(paired_df)}")

if len(paired_df) > 0:
    print("\nColumns in paired_df:")
    for col in paired_df.columns:
        print(f"  - {col}")
    
    print("\nFirst pair details:")
    first_row = paired_df.iloc[0]
    for col in paired_df.columns:
        print(f"  {col}: {first_row[col]}")