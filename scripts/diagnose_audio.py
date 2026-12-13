#!/usr/bin/env python3
"""
Diagnose audio file issues
"""

import os
import soundfile as sf
import librosa

def test_audio_files():
    """Test loading audio files"""
    
    print("Testing audio file loading...")
    
    # Test CREMA-D files
    cremad_dir = "data/raw/CREMA-D/AudioWAV"
    if os.path.exists(cremad_dir):
        files = [f for f in os.listdir(cremad_dir) if f.endswith('.wav')][:5]
        
        print(f"\nTesting {len(files)} CREMA-D files:")
        for filename in files:
            filepath = os.path.join(cremad_dir, filename)
            print(f"\n  File: {filename}")
            
            # Try soundfile
            try:
                audio, sr = sf.read(filepath)
                print(f"    ✓ soundfile: {audio.shape}, SR: {sr}")
            except Exception as e:
                print(f"    ✗ soundfile: {str(e)[:50]}")
            
            # Try librosa
            try:
                audio, sr = librosa.load(filepath, sr=None)
                print(f"    ✓ librosa: {audio.shape}, SR: {sr}")
            except Exception as e:
                print(f"    ✗ librosa: {str(e)[:50]}")
    
    # Test RAVDESS files
    ravdess_dir = "data/raw/RAVDESS/Audio_Speech_Actors_01-24"
    if os.path.exists(ravdess_dir):
        actors = [d for d in os.listdir(ravdess_dir) if os.path.isdir(os.path.join(ravdess_dir, d))]
        if actors:
            actor_dir = os.path.join(ravdess_dir, actors[0])
            files = [f for f in os.listdir(actor_dir) if f.endswith('.wav')][:2]
            
            print(f"\nTesting {len(files)} RAVDESS files from {actors[0]}:")
            for filename in files:
                filepath = os.path.join(actor_dir, filename)
                print(f"\n  File: {filename}")
                
                # Try soundfile
                try:
                    audio, sr = sf.read(filepath)
                    print(f"    ✓ soundfile: {audio.shape}, SR: {sr}")
                except Exception as e:
                    print(f"    ✗ soundfile: {str(e)[:50]}")
                
                # Try librosa
                try:
                    audio, sr = librosa.load(filepath, sr=None)
                    print(f"    ✓ librosa: {audio.shape}, SR: {sr}")
                except Exception as e:
                    print(f"    ✗ librosa: {str(e)[:50]}")

if __name__ == "__main__":
    test_audio_files()