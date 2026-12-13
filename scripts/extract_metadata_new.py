"""
Complete metadata extraction for RAVDESS dataset
"""
import sys
from pathlib import Path
import pandas as pd
import pickle

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from data.utils import RAVDESSMetadata, EMOTION_MAP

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
    print("RAVDESS METADATA EXTRACTION - FINAL WORKING VERSION")
    print("=" * 60)
    
    # Check if data exists
    if not data_root.exists():
        print(f"Error: Data directory not found: {data_root}")
        print("Please download and extract RAVDESS dataset first.")
        return
    
    print(f"Data root: {data_root}")
    print(f"Output directory: {output_dir}")
    
    # Step 1: Create metadata DataFrame
    print("\n1. Creating metadata DataFrame...")
    metadata_df = RAVDESSMetadata.create_metadata_df(data_root)
    
    if len(metadata_df) == 0:
        print("ERROR: No files found in dataset!")
        print("Check that:")
        print("1. Audio_Speech_Actors_01-24/ folder exists with Actor_* subfolders")
        print("2. Video_Speech_Actors_01-24/ folder exists with Actor_* subfolders")
        print("3. Both contain .wav/.mp4 files")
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
        
        # Debug info
        audio_count = len(metadata_df[(metadata_df['file_type'] == 'audio') & (metadata_df['vocal_channel'] == 1)])
        video_count = len(metadata_df[(metadata_df['file_type'] == 'video') & (metadata_df['vocal_channel'] == 1) & (metadata_df['modality'] == 1)])
        
        print(f"\n   Debug info:")
        print(f"   - Audio speech files (vocal_channel=1): {audio_count}")
        print(f"   - Video speech files (vocal_channel=1, modality=1): {video_count}")
        
        if audio_count == 0:
            print("   ✗ No audio speech files found!")
        if video_count == 0:
            print("   ✗ No video speech files found!")
        
        return
    
    print(f"   Total pairs found: {len(paired_df)}")
    print(f"   Unique emotions: {sorted(paired_df['emotion_label'].unique())}")
    
    # Determine actor column
    if 'actor_audio' in paired_df.columns:
        actors = sorted(paired_df['actor_audio'].unique())
        print(f"   Unique actors: {actors}")
    elif 'actor' in paired_df.columns:
        actors = sorted(paired_df['actor'].unique())
        print(f"   Unique actors: {actors}")
    else:
        print(f"   Available columns: {list(paired_df.columns)}")
    
    # Show emotion distribution
    emotion_dist = paired_df['emotion_label'].value_counts().sort_index()
    print("\n   Emotion distribution:")
    for emotion, count in emotion_dist.items():
        print(f"     {emotion}: {count}")
    
    # Step 3: Create splits
    print("\n3. Creating train/val/test splits...")
    splits = RAVDESSMetadata.create_splits(paired_df)
    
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
    
    # Create summary
    summary_path = output_dir / "summary.txt"
    with open(summary_path, 'w') as f:
        f.write("RAVDESS Dataset Summary\n")
        f.write("=" * 50 + "\n")
        f.write(f"Total files processed: {len(metadata_df)}\n")
        f.write(f"Audio files: {len(metadata_df[metadata_df['file_type'] == 'audio'])}\n")
        f.write(f"Video files: {len(metadata_df[metadata_df['file_type'] == 'video'])}\n")
        f.write(f"Speech files (vocal_channel=1): {len(metadata_df[metadata_df['vocal_channel'] == 1])}\n")
        f.write(f"Song files (vocal_channel=2): {len(metadata_df[metadata_df['vocal_channel'] == 2])}\n")
        f.write(f"Audio-video speech pairs: {len(paired_df)}\n")
        f.write(f"Unique emotions: {', '.join(sorted(paired_df['emotion_label'].unique()))}\n")
        f.write(f"Unique actors: {len(actors)}\n")
        f.write(f"Train/Validation/Test split: {len(train_df)}/{len(val_df)}/{len(test_df)}\n")
    
    print(f"   ✓ Summary saved: {summary_path}")
    
    print("\n" + "=" * 60)
    print("METADATA EXTRACTION COMPLETE!")
    print("=" * 60)
    
    # Final summary
    print(f"\nFINAL SUMMARY:")
    print(f"- Total files: {len(metadata_df)}")
    print(f"- Audio files: {len(metadata_df[metadata_df['file_type'] == 'audio'])}")
    print(f"- Video files: {len(metadata_df[metadata_df['file_type'] == 'video'])}")
    print(f"- Speech files: {len(metadata_df[metadata_df['vocal_channel'] == 1])}")
    print(f"- Song files: {len(metadata_df[metadata_df['vocal_channel'] == 2])}")
    print(f"- Audio-video pairs: {len(paired_df)}")
    
    # Expected values
    expected_audio = 1440  # 24 actors × 60 speech files
    expected_video_speech = 1440  # Should match audio
    actual_pairs = len(paired_df)
    
    print(f"\nExpected vs Actual:")
    print(f"  Audio speech files: Expected {expected_audio}, Actual {len(metadata_df[(metadata_df['file_type'] == 'audio') & (metadata_df['vocal_channel'] == 1)])}")
    print(f"  Video speech files: Expected {expected_video_speech}, Actual {len(metadata_df[(metadata_df['file_type'] == 'video') & (metadata_df['vocal_channel'] == 1) & (metadata_df['modality'] == 1)])}")
    print(f"  Audio-video pairs: Expected {min(expected_audio, expected_video_speech)}, Actual {actual_pairs}")
    
    if actual_pairs == expected_audio:
        print(f"\n✅ PERFECT! Found all {expected_audio} expected pairs!")
    elif actual_pairs > 0:
        print(f"\n✅ GOOD! Found {actual_pairs} pairs")
    else:
        print(f"\n❌ No pairs found. Check dataset structure.")
    
    print(f"\nOutput files created in:")
    print(f"  {output_dir}")
    print(f"  {splits_dir}")

if __name__ == "__main__":
    main()