"""
Main script for preprocessing RAVDESS dataset
"""

import sys
from pathlib import Path
import pandas as pd
import pickle
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data.preprocessing import AudioPreprocessor, VisualPreprocessor
from data.utils import RAVDESSMetadata

def preprocess_audio_features(audio_processor, paired_df, output_dir):
    """Preprocess audio features for all paired files"""
    
    print("\n" + "=" * 60)
    print("AUDIO FEATURE EXTRACTION")
    print("=" * 60)
    
    # Create output directory
    audio_output_dir = output_dir / "audio_features"
    audio_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each audio file
    audio_paths = paired_df['file_path_audio'].tolist()
    audio_features = {}
    
    for idx, audio_path in enumerate(tqdm(audio_paths, desc="Extracting audio features")):
        try:
            # Extract features
            features = audio_processor.extract_features(audio_path)
            
            if features is not None:
                # Get base name
                base_name = Path(audio_path).stem
                
                # Save features
                save_path = audio_output_dir / f"{base_name}.pkl"
                with open(save_path, 'wb') as f:
                    pickle.dump(features, f)
                
                # Store in dictionary
                audio_features[base_name] = {
                    'mel_spec': features['mel_spectrogram'],
                    'mfcc': features['mfcc'],
                    'waveform': features['waveform'],
                    'save_path': str(save_path)
                }
                
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            continue
    
    print(f"\n✓ Processed {len(audio_features)} audio files")
    print(f"  Saved to: {audio_output_dir}")
    
    return audio_features

def preprocess_visual_features(visual_processor, paired_df, output_dir):
    """Preprocess visual features for all paired files"""
    
    print("\n" + "=" * 60)
    print("VISUAL FEATURE EXTRACTION")
    print("=" * 60)
    
    # Create output directory
    visual_output_dir = output_dir / "visual_features"
    visual_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each video file
    video_paths = paired_df['file_path_video'].tolist()
    visual_features = {}
    
    for idx, video_path in enumerate(tqdm(video_paths, desc="Extracting visual features")):
        try:
            # Extract features
            features = visual_processor.extract_visual_features(video_path)
            
            if features is not None:
                # Get base name
                base_name = Path(video_path).stem
                
                # Save features
                save_path = visual_output_dir / f"{base_name}.pkl"
                with open(save_path, 'wb') as f:
                    pickle.dump(features, f)
                
                # Store in dictionary
                visual_features[base_name] = {
                    'frames': features['frames'],
                    'face_images': features['face_images'],
                    'save_path': str(save_path)
                }
                
        except Exception as e:
            print(f"Error processing {video_path}: {e}")
            continue
    
    print(f"\n✓ Processed {len(visual_features)} video files")
    print(f"  Saved to: {visual_output_dir}")
    
    return visual_features

def create_feature_mapping(paired_df, audio_features, visual_features, output_dir):
    """Create mapping between audio and visual features"""
    
    print("\n" + "=" * 60)
    print("CREATING FEATURE MAPPING")
    print("=" * 60)
    
    mapping_data = []
    
    for _, row in paired_df.iterrows():
        audio_base = Path(row['file_path_audio']).stem
        video_base = Path(row['file_path_video']).stem
        
        # Both features should exist
        if audio_base in audio_features and video_base in visual_features:
            mapping_data.append({
                'pair_id': row['pair_id'],
                'audio_path': audio_features[audio_base]['save_path'],
                'visual_path': visual_features[video_base]['save_path'],
                'emotion': row['emotion'],
                'emotion_label': row['emotion_label'],
                'emotion_id': row['emotion_id'],
                'actor': row['actor'],
                'audio_features': {
                    'mel_shape': audio_features[audio_base]['mel_spec'].shape,
                    'mfcc_shape': audio_features[audio_base]['mfcc'].shape
                },
                'visual_features': {
                    'frames_shape': visual_features[video_base]['frames'].shape
                }
            })
    
    # Create DataFrame
    mapping_df = pd.DataFrame(mapping_data)
    
    # Save mapping
    mapping_path = output_dir / "feature_mapping.csv"
    mapping_df.to_csv(mapping_path, index=False)
    
    print(f"\n✓ Created mapping for {len(mapping_df)} synchronized pairs")
    print(f"  Saved to: {mapping_path}")
    
    # Print statistics
    print("\nFeature Statistics:")
    print(f"  Audio mel spectrogram shape: {mapping_df.iloc[0]['audio_features']['mel_shape']}")
    print(f"  Audio MFCC shape: {mapping_df.iloc[0]['audio_features']['mfcc_shape']}")
    print(f"  Visual frames shape: {mapping_df.iloc[0]['visual_features']['frames_shape']}")
    
    return mapping_df

def main():
    """Main preprocessing function"""
    
    # Paths
    project_root = Path(__file__).parent.parent
    data_root = project_root / "data"
    raw_data_dir = data_root / "raw" / "RAVDESS"
    processed_dir = data_root / "processed"
    splits_dir = data_root / "splits"
    
    print("=" * 60)
    print("RAVDESS DATASET PREPROCESSING")
    print("=" * 60)
    
    # Check if data exists
    if not raw_data_dir.exists():
        print(f"Error: Data directory not found: {raw_data_dir}")
        print("Please download RAVDESS dataset first.")
        return
    
    # Load splits
    splits_path = splits_dir / "dataset_splits.pkl"
    if not splits_path.exists():
        print(f"Error: Splits not found: {splits_path}")
        print("Please run extract_metadata.py first.")
        return
    
    with open(splits_path, 'rb') as f:
        splits = pickle.load(f)
    
    # Get combined DataFrame for all splits
    train_df = splits['train']
    val_df = splits['val']
    test_df = splits['test']
    
    # Combine all data for preprocessing
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    print(f"\nTotal pairs to process: {len(all_df)}")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Initialize processors
    print("\nInitializing processors...")
    audio_processor = AudioPreprocessor(
        sr=22050,
        n_mels=128,
        n_fft=2048,
        hop_length=512,
        duration=3.0
    )
    
    visual_processor = VisualPreprocessor(
        target_size=(224, 224),
        fps=25,
        max_frames=75
    )
    
    # Process audio features
    audio_features = preprocess_audio_features(audio_processor, all_df, processed_dir)
    
    # Process visual features
    visual_features = preprocess_visual_features(visual_processor, all_df, processed_dir)
    
    # Create feature mapping
    mapping_df = create_feature_mapping(all_df, audio_features, visual_features, processed_dir)
    
    # Split mapping by original splits
    train_mapping = mapping_df[mapping_df['pair_id'].isin(train_df['pair_id'])]
    val_mapping = mapping_df[mapping_df['pair_id'].isin(val_df['pair_id'])]
    test_mapping = mapping_df[mapping_df['pair_id'].isin(test_df['pair_id'])]
    
    # Save split mappings
    train_mapping.to_csv(splits_dir / "train_features.csv", index=False)
    val_mapping.to_csv(splits_dir / "val_features.csv", index=False)
    test_mapping.to_csv(splits_dir / "test_features.csv", index=False)
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE!")
    print("=" * 60)
    
    # Final summary
    print("\nSummary:")
    print(f"- Total processed pairs: {len(mapping_df)}")
    print(f"- Train features: {len(train_mapping)}")
    print(f"- Validation features: {len(val_mapping)}")
    print(f"- Test features: {len(test_mapping)}")
    print(f"- Audio features saved in: {processed_dir / 'audio_features'}")
    print(f"- Visual features saved in: {processed_dir / 'visual_features'}")
    print(f"- Feature mappings saved in: {splits_dir}")

if __name__ == "__main__":
    main()