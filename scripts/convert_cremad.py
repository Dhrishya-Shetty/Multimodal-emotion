# scripts/convert_cremad.py
import os
import subprocess
from pathlib import Path

def convert_cremad_audio():
    """Convert CREMA-D audio files to standard WAV format"""
    
    input_dir = Path("data/raw/CREMA-D/AudioWAV")
    output_dir = Path("data/raw/CREMA-D/AudioWAV_fixed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    wav_files = list(input_dir.glob("*.wav"))
    print(f"Found {len(wav_files)} CREMA-D files to convert")
    
    for i, wav_file in enumerate(wav_files):
        output_file = output_dir / wav_file.name
        if output_file.exists():
            continue
            
        # Use ffmpeg to convert to standard PCM WAV
        cmd = [
            'ffmpeg', '-i', str(wav_file),
            '-acodec', 'pcm_s16le',  # 16-bit PCM
            '-ar', '16000',           # 16kHz sample rate
            '-ac', '1',               # Mono
            '-y',                     # Overwrite
            str(output_file)
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            if (i + 1) % 100 == 0:
                print(f"Converted {i + 1}/{len(wav_files)} files")
        except subprocess.CalledProcessError as e:
            print(f"Failed: {wav_file.name}")
    
    print(f"\n✓ Conversion complete! Files saved to {output_dir}")

if __name__ == "__main__":
    convert_cremad_audio()