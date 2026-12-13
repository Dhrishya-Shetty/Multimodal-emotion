"""
Fixed metadata extraction script
"""
import sys
from pathlib import Path
import pandas as pd
import pickle

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from data.utils import RAVDESSMetadata

def create_splits(paired_df, test_size=0.2, val_size=0.1, random_state=42):
    """
    Create train/val/test splits ensuring no actor overlap
    """
    import numpy as np
    
    # Get unique actors
    actors = sorted(paired_df['actor'].unique())
    np.random.seed(random_state)
    np.random.shuffle(actors)
    
    # Split actors
    n_test = max(1, int(len(actors) * test_size))
    n_val = max(1, int(len(actors) * val_size))
    
    test_actors = actors[:n_test]
    val_actors = actors[n_test:n_test + n_val]
    train_actors = actors[n_test + n_val:]
    
    # Create splits
    train_df = paired_df[paired_df['actor'].isin(train_actors)].copy()
    val_df = paired_df[paired_df['actor'].isin(val_actors)].copy()
    test_df = paired_df[paired_df['actor'].isin(test_actors)].copy()
    
    # Reset indices
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    
    # Add split labels
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'val'  # We'll use val as test during development
    
    return {
        'train': train_df,
        'val': val_df,
        'test': test_df,
        'actors': {
            'train': train_actors,
            'val': val_actors,
            'test': test_actors
        }
    }

def main():
    """Main function"""
    
    # Paths
    data_root = project_root / "data" / "raw" / "RAVDESS"
    output_dir = project_root / "data" / "processed" / "metadata"
    splits_dir = project_root / "data" / "splits"
    
    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("RAVDESS METADATA EXTRACTION (FIXED)")
    print("=" * 60)
    
    # Check if data exists
    if not data_root.exists():
        print(f"Error: Data directory not found: {data_root}")
        return
    
    print(f"Data root: {data_root}")
    print(f"Output directory: {output_dir}")
    
    # Step 1: Create metadata DataFrame
    print("\n1. Creating metadata DataFrame...")
    metadata_df = RAVDESSMetadata.create_metadata_df(data_root)
    
    print(f"   Total files found: {len(metadata_df)}")
    print(f"   Audio files: {len(metadata_df[metadata_df['file_type'] == 'audio'])}")
    print(f"   Video files: {len(metadata_df[metadata_df['file_type'] == 'video'])}")
    
    if len(metadata_df) == 0:
        print("ERROR: No files found!")
        return
    
    # Step 2: Find audio-video pairs
    print("\n2. Finding audio-video pairs...")
    paired_df = RAVDESSMetadata.find_audio_video_pairs(metadata_df)
    
    if len(paired_df) == 0:
        print("   ERROR: No pairs found!")
        print("   Debug info:")
        print(f"   - Unique audio pair_ids: {metadata_df[metadata_df['file_type'] == 'audio']['pair_id'].nunique()}")
        print(f"   - Unique video pair_ids: {metadata_df[metadata_df['file_type'] == 'video']['pair_id'].nunique()}")
        
        # Show mismatch
        audio_ids = set(metadata_df[metadata_df['file_type'] == 'audio']['pair_id'])
        video_ids = set(metadata_df[metadata_df['file_type'] == 'video']['pair_id'])
        common = audio_ids.intersection(video_ids)
        print(f"   - Common pair_ids: {len(common)}")
        
        if len(common) == 0:
            print("\n   First 5 audio pair_ids:")
            for pid in list(audio_ids)[:5]:
                print(f"     {pid}")
            print("\n   First 5 video pair_ids:")
            for pid in list(video_ids)[:5]:
                print(f"     {pid}")
        return
    
    print(f"   Total pairs found: {len(paired_df)}")
    print(f"   Unique emotions: {sorted(paired_df['emotion_label'].unique())}")
    print(f"   Unique actors: {sorted(paired_df['actor'].unique())}")
    
    # Show emotion distribution
    emotion_dist = paired_df['emotion_label'].value_counts().sort_index()
    print("\n   Emotion distribution:")
    for emotion, count in emotion_dist.items():
        print(f"     {emotion}: {count}")
    
    # Step 3: Create splits
    print("\n3. Creating train/val/test splits...")
    splits = create_splits(paired_df)
    
    train_df = splits['train']
    val_df = splits['val']
    test_df = splits['test']
    
    print(f"   Train samples: {len(train_df)} (actors: {len(splits['actors']['train'])})")
    print(f"   Val samples: {len(val_df)} (actors: {len(splits['actors']['val'])})")
    print(f"   Test samples: {len(test_df)} (actors: {len(splits['actors']['test'])})")
    
    # Step 4: Save metadata
    print("\n4. Saving metadata and splits...")
    
    # Save full metadata
    metadata_path = output_dir / "full_metadata.csv"
    metadata_df.to_csv(metadata_path, index=False)
    print(f"   ✓ Full metadata saved: {metadata_path}")
    
    # Save paired metadata
    paired_path = output_dir / "paired_metadata.csv"
    paired_df.to_csv(paired_path, index=False)
    print(f"   ✓ Paired metadata saved: {paired_path}")
    
    # Save splits
    splits_path = splits_dir / "dataset_splits.pkl"
    with open(splits_path, 'wb') as f:
        pickle.dump(splits, f)
    print(f"   ✓ Splits saved: {splits_path}")
    
    # Save split DataFrames as CSV
    train_df.to_csv(splits_dir / "train_split.csv", index=False)
    val_df.to_csv(splits_dir / "val_split.csv", index=False)
    test_df.to_csv(splits_dir / "test_split.csv", index=False)
    
    print("\n" + "=" * 60)
    print("METADATA EXTRACTION COMPLETE!")
    print("=" * 60)
    
    # Print summary
    print(f"\nSummary:")
    print(f"- Total files processed: {len(metadata_df)}")
    print(f"- Audio-video pairs: {len(paired_df)}")
    print(f"- Emotions: {list(RAVDESSMetadata.EMOTION_MAP.values())}")
    print(f"- Train/Val/Test: {len(train_df)}/{len(val_df)}/{len(test_df)}")

if __name__ == "__main__":
    main()