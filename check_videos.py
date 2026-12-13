# Save as check_videos.py
import os
from pathlib import Path

print("=" * 60)
print("VIDEO DATASET CHECK")
print("=" * 60)

project_root = Path.cwd()
ravdess_path = project_root / "data" / "raw" / "RAVDESS"

print(f"Checking: {ravdess_path}")

if not ravdess_path.exists():
    print("ERROR: RAVDESS folder not found!")
    exit(1)

# List everything in RAVDESS folder
print("\nContents of RAVDESS folder:")
for item in ravdess_path.iterdir():
    item_type = "DIR" if item.is_dir() else "FILE"
    print(f"  [{item_type}] {item.name}")

# Look for video-related folders
print("\nLooking for video files...")
video_found = False

# Check for expected video folder
expected_video = "Video_Speech_Actors_01-24"
video_path = ravdess_path / expected_video

if video_path.exists() and video_path.is_dir():
    print(f"✓ Found video folder: {expected_video}")
    video_found = True
    
    # Count actor directories
    actor_dirs = list(video_path.glob("Actor_*"))
    print(f"  Found {len(actor_dirs)} actor directories")
    
    if actor_dirs:
        # Check first actor directory
        sample_actor = actor_dirs[0]
        video_files = list(sample_actor.glob("*.mp4"))
        print(f"  Sample: {sample_actor.name} has {len(video_files)} video files")
        
        if video_files:
            print(f"  First video: {video_files[0].name}")
else:
    print(f"✗ Expected video folder not found: {expected_video}")
    
    # Look for any video files
    print("\nSearching for video files in entire RAVDESS folder...")
    all_mp4_files = list(ravdess_path.rglob("*.mp4"))
    all_avi_files = list(ravdess_path.rglob("*.avi"))
    all_mov_files = list(ravdess_path.rglob("*.mov"))
    
    if all_mp4_files:
        print(f"Found {len(all_mp4_files)} .mp4 files in unexpected locations:")
        for mp4 in all_mp4_files[:5]:  # Show first 5
            print(f"  {mp4.relative_to(ravdess_path)}")
    elif all_avi_files:
        print(f"Found {len(all_avi_files)} .avi files")
    elif all_mov_files:
        print(f"Found {len(all_mov_files)} .mov files")
    else:
        print("No video files found anywhere!")

print("\n" + "=" * 60)
print("RECOMMENDED ACTION")
print("=" * 60)

if not video_found:
    print("1. Extract Video_Speech_Actors_01-24.zip")
    print("2. Ensure it creates a FOLDER (not just extracts files)")
    print("3. Folder structure should be:")
    print("   Video_Speech_Actors_01-24/")
    print("   ├── Actor_01/")
    print("   │   ├── 01-01-01-01-01-01-01.mp4")
    print("   │   └── ...")
    print("   └── Actor_02/")
    print("       └── ...")
else:
    print("Video folder exists! The script should work now.")
    print("Run: python scripts/extract_metadata.py")