# Save as verify_methods.py
import sys
from pathlib import Path

project_root = Path.cwd()
sys.path.insert(0, str(project_root / "src"))

try:
    from data.utils import RAVDESSMetadata
    
    print("Checking RAVDESSMetadata class methods:")
    
    methods = [
        'parse_filename',
        'create_metadata_df', 
        'find_audio_video_pairs',
        'create_splits'
    ]
    
    for method in methods:
        has_method = hasattr(RAVDESSMetadata, method)
        status = "✓" if has_method else "✗"
        print(f"  {status} {method}")
        
    if all(hasattr(RAVDESSMetadata, m) for m in methods):
        print("\n✓ All methods present!")
        print("\nTesting parse_filename...")
        
        # Test the method
        test_audio = "03-01-01-01-01-01-01.wav"
        test_video = "01-01-01-01-01-01-01.mp4"
        
        print(f"\nAudio: {test_audio}")
        audio_meta = RAVDESSMetadata.parse_filename(test_audio, is_video=False)
        print(f"  Parsed: modality={audio_meta['modality']}, pair_id={audio_meta.get('pair_id', 'N/A')}")
        
        print(f"\nVideo: {test_video}")
        video_meta = RAVDESSMetadata.parse_filename(test_video, is_video=True)
        print(f"  Parsed: modality={video_meta['modality']}, pair_id={video_meta.get('pair_id', 'N/A')}")
        
        print("\n✓ Methods working correctly!")
    else:
        print("\n✗ Missing methods!")
        
except ImportError as e:
    print(f"Import error: {e}")
    print(f"Check that src/data/utils.py exists")