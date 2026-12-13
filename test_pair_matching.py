"""
Test audio-video pair matching with fixed imports
"""
import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

print("=" * 60)
print("TESTING IMPORTS AND PAIR MATCHING")
print("=" * 60)

print(f"Project root: {project_root}")
print(f"Python path: {sys.executable}")
print(f"System path:")
for p in sys.path[:5]:
    print(f"  {p}")

# Try to import
try:
    from data.utils import RAVDESSMetadata, EMOTION_MAP
    print("\n✓ Successfully imported RAVDESSMetadata")
except ImportError as e:
    print(f"\n✗ Import error: {e}")
    
    # Try alternative import
    print("\nTrying alternative import...")
    try:
        # Check if utils.py exists
        utils_path = project_root / "src" / "data" / "utils.py"
        print(f"Looking for: {utils_path}")
        print(f"Exists: {utils_path.exists()}")
        
        if utils_path.exists():
            # Manual import
            import importlib.util
            spec = importlib.util.spec_from_file_location("utils", utils_path)
            utils_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(utils_module)
            RAVDESSMetadata = utils_module.RAVDESSMetadata
            EMOTION_MAP = utils_module.EMOTION_MAP
            print("✓ Manually imported RAVDESSMetadata")
        else:
            print("✗ utils.py not found!")
            sys.exit(1)
    except Exception as e2:
        print(f"✗ Manual import failed: {e2}")
        sys.exit(1)

# Test parsing
print("\n" + "=" * 60)
print("TESTING FILENAME PARSING")
print("=" * 60)

# Test with updated parse_filename method (needs is_video parameter)
try:
    # Test audio file
    print("\n1. Testing audio file parsing:")
    audio_filename = "03-01-01-01-01-01-01.wav"
    print(f"File: {audio_filename}")
    
    # Check if method accepts is_video parameter
    import inspect
    sig = inspect.signature(RAVDESSMetadata.parse_filename)
    params = list(sig.parameters.keys())
    
    if 'is_video' in params:
        audio_meta = RAVDESSMetadata.parse_filename(audio_filename, is_video=False)
    else:
        audio_meta = RAVDESSMetadata.parse_filename(audio_filename)
    
    print(f"  Parsed: {audio_meta}")
    
    # Test video file
    print("\n2. Testing video file parsing:")
    video_filename = "01-01-01-01-01-01-01.mp4"
    print(f"File: {video_filename}")
    
    if 'is_video' in params:
        video_meta = RAVDESSMetadata.parse_filename(video_filename, is_video=True)
    else:
        video_meta = RAVDESSMetadata.parse_filename(video_filename)
    
    print(f"  Parsed: {video_meta}")
    
except Exception as e:
    print(f"✗ Parsing error: {e}")
    import traceback
    traceback.print_exc()

# Test with actual data
print("\n" + "=" * 60)
print("TESTING WITH ACTUAL DATASET")
print("=" * 60)

data_root = project_root / "data" / "raw" / "RAVDESS"

if data_root.exists():
    print(f"Data root: {data_root}")
    
    # List contents
    print("\nDataset contents:")
    for item in data_root.iterdir():
        if item.is_dir():
            actor_dirs = list(item.glob("Actor_*"))
            print(f"  {item.name}: {len(actor_dirs)} actor directories")
    
    # Quick test: check if we can find matching files
    print("\nLooking for matching audio-video files...")
    
    audio_dir = data_root / "Audio_Speech_Actors_01-24" / "Actor_01"
    video_dir = data_root / "Video_Speech_Actors_01-24" / "Actor_01"
    
    if audio_dir.exists() and video_dir.exists():
        # Get first audio file
        audio_files = list(audio_dir.glob("*.wav"))
        video_files = list(video_dir.glob("*.mp4"))
        
        print(f"  Audio files in Actor_01: {len(audio_files)}")
        print(f"  Video files in Actor_01: {len(video_files)}")
        
        if audio_files and video_files:
            # Show first of each
            first_audio = audio_files[0].name
            first_video = video_files[0].name
            
            print(f"\n  First audio: {first_audio}")
            print(f"  First video: {first_video}")
            
            # Extract codes
            audio_parts = first_audio.replace('.wav', '').split('-')
            video_parts = first_video.replace('.mp4', '').split('-')
            
            print(f"\n  Audio codes: {'-'.join(audio_parts[1:])}")  # Skip modality
            print(f"  Video codes: {'-'.join(video_parts[1:])}")  # Skip modality
            
            # Check if they match (ignoring modality)
            match = audio_parts[1:] == video_parts[1:]
            print(f"  Match (ignoring modality): {match}")
            
            if match:
                print("  ✓ Files represent the same content!")
            else:
                print("  ✗ Files don't match")
                
                # Look for matching video
                expected_video = f"01-{'-'.join(audio_parts[1:])}.mp4"
                print(f"\n  Looking for matching video: {expected_video}")
                
                matching_videos = [f for f in video_files if f.name == expected_video]
                if matching_videos:
                    print(f"  ✓ Found matching video!")
                else:
                    print(f"  ✗ No matching video found")
                    print(f"  Available videos starting with '01-{audio_parts[1]}-':")
                    matching_prefix = [f.name for f in video_files if f.name.startswith(f"01-{audio_parts[1]}-")]
                    for v in matching_prefix[:5]:
                        print(f"    {v}")
    
else:
    print(f"✗ Data directory not found: {data_root}")

print("\n" + "=" * 60)
print("NEXT STEPS")
print("=" * 60)
print("Based on the output above:")
print("1. If imports work, update utils.py with the new parse_filename method")
print("2. If files don't match, we need to debug the matching logic")
print("3. Run: python scripts/extract_metadata.py (after fixing)")