"""
Final working metadata extraction for RAVDESS dataset
"""
import sys
from pathlib import Path
import pandas as pd
import pickle
import numpy as np

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from data.utils import RAVDESSMetadata, EMOTION_MAP

def create_splits_fixed(paired_df, test_size=0.2, val_size=0.1, random_state=42):
    """
    Create train/val/test splits ensuring no actor overlap
    """
    # Determine which actor column to use
    if 'actor_audio' in paired_df.columns:
        actor_col = 'actor_audio'
    elif 'actor' in paired_df.columns:
        actor_col = 'actor'
    else:
        raise ValueError("No actor column found in paired_df")
    
    # Get unique actors
    actors = sorted(paired_df[actor_col].unique())
    np.random.seed(random_state)
    np.random.shuffle(actors)
    
    # Split actors
    n_test = max(1, int(len(actors) * test_size))
    n_val = max(1, int(len(actors) * val_size))
    
    test_actors = actors[:n_test]
    val_actors = actors[n_test:n_test + n_val]
    train_actors = actors[n_test + n_val:]
    
    # Create splits
    train_df = paired_df[paired_df[actor_col].isin(train_actors)].copy()
    val_df = paired_df[paired_df[actor_col].isin(val_actors)].copy()
    test_df = paired_df[paired_df[actor_col].isin(test_actors)].copy()
    
    # Reset indices
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    
    # Add split labels
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'
    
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
    """Main function to extract metadata and create splits"""
    
    # Paths
    data_root = project_root / "data" / "raw" / "RAVDESS"
    output_dir = project_root / "data" / "processed" / "metadata"
    splits_dir = project_root / "data" / "splits"
    
    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("RAVDESS METADATA EXTRACTION - FINAL")
    print("=" * 60)
    
    # Check if data exists
    if not data_root.exists():
        print(f"Error: Data directory not found: {data_root}")
        return
    
    print(f"Data root: {data_root}")
    
    # Step 1: Create metadata DataFrame
    print("\n1. Creating metadata DataFrame...")
    metadata_df = RAVDESSMetadata.create_metadata_df(data_root)
    
    if len(metadata_df) == 0:
        print("ERROR: No files found!")
        return
    
    print(f"   Total files found: {len(metadata_df)}")
    print(f"   Audio files: {len(metadata_df[metadata_df['file_type'] == 'audio'])}")
    print(f"   Video files: {len(metadata_df[metadata_df['file_type'] == 'video'])}")
    
    # Show vocal channel distribution
    print(f"\n   Vocal channel distribution:")
    for vc in sorted(metadata_df['vocal_channel'].unique()):
        count = len(metadata_df[metadata_df['vocal_channel'] == vc])
        vc_type = "Speech" if vc == 1 else "Song" if vc == 2 else "Unknown"
        print(f"     {vc} ({vc_type}): {count} files")
    
    # Step 2: Find audio-video pairs
    print("\n2. Finding audio-video pairs...")
    paired_df = RAVDESSMetadata.find_audio_video_pairs(metadata_df)
    
    if len(paired_df) == 0:
        print("   ERROR: No audio-video pairs found!")
        return
    
    print(f"   Total unique pairs found: {len(paired_df)}")
    print(f"   Unique emotions: {sorted(paired_df['emotion_label'].unique())}")
    
    # Determine actor column
    if 'actor_audio' in paired_df.columns:
        actor_col = 'actor_audio'
        actors = sorted(paired_df[actor_col].unique())
        print(f"   Unique actors: {actors}")
    else:
        print(f"   Available columns: {list(paired_df.columns)}")
        actor_col = 'actor' if 'actor' in paired_df.columns else None
    
    # Show emotion distribution
    emotion_dist = paired_df['emotion_label'].value_counts().sort_index()
    print("\n   Emotion distribution in pairs:")
    for emotion, count in emotion_dist.items():
        print(f"     {emotion}: {count} pairs")
    
    # Step 3: Create splits
    print("\n3. Creating train/val/test splits...")
    splits = create_splits_fixed(paired_df)
    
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
    
    # Create a simple summary file
    summary_path = output_dir / "summary.txt"
    with open(summary_path, 'w') as f:
        f.write("RAVDESS Dataset Summary\n")
        f.write("=" * 40 + "\n")
        f.write(f"Total files: {len(metadata_df)}\n")
        f.write(f"Audio files: {len(metadata_df[metadata_df['file_type'] == 'audio'])}\n")
        f.write(f"Video files: {len(metadata_df[metadata_df['file_type'] == 'video'])}\n")
        f.write(f"Audio-video pairs: {len(paired_df)}\n")
        f.write(f"Emotions: {', '.join(sorted(paired_df['emotion_label'].unique()))}\n")
        f.write(f"Train/Val/Test: {len(train_df)}/{len(val_df)}/{len(test_df)}\n")
    
    print(f"   ✓ Summary saved: {summary_path}")
    
    print("\n" + "=" * 60)
    print("METADATA EXTRACTION COMPLETE!")
    print("=" * 60)
    
    # Print final summary
    print(f"\nFINAL SUMMARY:")
    print(f"- Total files processed: {len(metadata_df)}")
    print(f"- Speech files (vocal_channel=01): {len(metadata_df[metadata_df['vocal_channel'] == 1])}")
    print(f"- Song files (vocal_channel=02): {len(metadata_df[metadata_df['vocal_channel'] == 2])}")
    print(f"- Audio-video speech pairs: {len(paired_df)} (should be 1440)")
    print(f"- Emotions: {list(EMOTION_MAP.values())}")
    print(f"- Train/Val/Test split: {len(train_df)}/{len(val_df)}/{len(test_df)}")
    
    # Expected count check
    expected_pairs = 1440  # 24 actors × 60 speech files
    actual_pairs = len(paired_df)
    
    if actual_pairs == expected_pairs:
        print(f"\n✓ PERFECT! Found all {expected_pairs} expected pairs!")
    elif actual_pairs > expected_pairs:
        print(f"\n⚠ Warning: Found {actual_pairs} pairs, expected {expected_pairs}")
        print(f"  (Video dataset might include both modality 01 and 02 files)")
    else:
        print(f"\n⚠ Warning: Found {actual_pairs} pairs, expected {expected_pairs}")
        print(f"  Some files might be missing or mislabeled")

if __name__ == "__main__":
    main()