import sys
import subprocess
from pathlib import Path

# Get the project root dynamically
project_root = Path.cwd()
video_dir = project_root / "data" / "raw" / "RAVDESS" / "Video_Speech_Actors_01-24"
out_dir = project_root / "data" / "processed" / "ravdess"

print(f"Checking video path: {video_dir}")
print(f"Exists? {video_dir.exists()}")

if not video_dir.exists():
    print("❌ ERROR: The Video directory does not exist! Check your folder names.")
    sys.exit(1)

# Run the preprocessor script with correct absolute paths
cmd = [
    sys.executable,
    "scripts/preprocess_ravdess.py",
    "--root", str(video_dir),
    "--out", str(out_dir)
]

print(f"Running: {' '.join(cmd)}\n")
subprocess.run(cmd)