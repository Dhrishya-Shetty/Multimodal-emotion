"""
Extract clean audio from CREMA-D MP4 videos
Skip corrupted WAV files entirely
"""
import subprocess
from pathlib import Path
import librosa
import numpy as np
from tqdm import tqdm

def extract_audio_from_mp4(video_path, output_audio_path):
    """Extract audio from MP4 video using ffmpeg"""
    try:
        cmd = [
            'ffmpeg', '-i', str(video_path),
            '-acodec', 'pcm_s16le',  # PCM 16-bit
            '-ar', '16000',           # 16kHz
            '-ac', '1',               # Mono
            '-y',                     # Overwrite
            str(output_audio_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        return result.returncode == 0
    except Exception as e:
        print(f"Error: {e}")
        return False

def main():
    print("="*60)
    print("EXTRACTING AUDIO FROM CREMA-D MP4 VIDEOS")
    print("="*60)
    
    # Paths
    video_dir = Path("data/raw/CREMA-D/VideoFLV")
    output_audio_dir = Path("data/raw/CREMA-D/Audio_from_Video")
    output_audio_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all MP4/FLV files
    video_files = []
    for ext in ['*.mp4', '*.MP4', '*.flv', '*.FLV']:
        video_files.extend(video_dir.glob(ext))
    
    print(f"Found {len(video_files)} video files")
    
    if len(video_files) == 0:
        print("No video files found! Check the path.")
        return
    
    success_count = 0
    for video_path in tqdm(video_files, desc="Extracting audio"):
        audio_filename = video_path.stem + '.wav'
        audio_path = output_audio_dir / audio_filename
        
        # Skip if already exists
        if audio_path.exists():
            success_count += 1
            continue
        
        # Extract audio
        if extract_audio_from_mp4(video_path, audio_path):
            success_count += 1
    
    print(f"\n✓ Extracted audio from {success_count}/{len(video_files)} videos")
    print(f"✓ Audio saved to: {output_audio_dir}")
    
    # Test one file
    test_audio = list(output_audio_dir.glob("*.wav"))[0]
    print(f"\nTesting extracted audio: {test_audio.name}")
    try:
        audio, sr = librosa.load(test_audio, sr=16000, duration=2.0)
        print(f"✓ Success! Shape: {audio.shape}, SR: {sr}")
        print(f"✓ Mean: {audio.mean():.4f}, Std: {audio.std():.4f}")
    except Exception as e:
        print(f"✗ Failed: {e}")

if __name__ == "__main__":
    main()