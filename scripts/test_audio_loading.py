#!/usr/bin/env python3
"""
Test audio loading and feature extraction
"""

import os
import numpy as np
import librosa
import soundfile as sf

def test_audio_file(filepath):
    """Test loading a single audio file"""
    print(f"\nTesting: {filepath}")
    
    try:
        # Method 1: librosa
        print("1. Loading with librosa...")
        audio, sr = librosa.load(filepath, sr=16000, duration=3.0)
        print(f"   ✓ Success! Audio shape: {audio.shape}, Sample rate: {sr}")
        
        # Extract MFCC
        print("2. Extracting MFCC features...")
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, hop_length=512)
        print(f"   ✓ MFCC shape: {mfccs.shape}")
        
        # Check if consistent
        expected_frames = 94  # 3s * 16000 / 512 ≈ 94
        if mfccs.shape[1] == expected_frames:
            print(f"   ✓ Correct number of frames: {mfccs.shape[1]}")
        else:
            print(f"   ⚠ Unexpected frames: {mfccs.shape[1]} (expected: {expected_frames})")
            # Pad/trim to expected frames
            if mfccs.shape[1] < expected_frames:
                pad_width = expected_frames - mfccs.shape[1]
                mfccs = np.pad(mfccs, ((0, 0), (0, pad_width)), mode='constant')
            else:
                mfccs = mfccs[:, :expected_frames]
            print(f"   ✓ Fixed to: {mfccs.shape}")
        
        return True
        
    except Exception as e:
        print(f"   ✗ Error: {e}")
        
        # Try soundfile as backup
        try:
            print("3. Trying soundfile as backup...")
            audio, sr = sf.read(filepath)
            print(f"   ✓ Soundfile worked! Shape: {audio.shape}, SR: {sr}")
            
            # Resample if needed
            if sr != 16000:
                print(f"   Resampling from {sr} to 16000...")
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                sr = 16000
            
            # Trim to 3 seconds
            max_samples = 3 * sr
            if len(audio) > max_samples:
                audio = audio[:max_samples]
            else:
                audio = np.pad(audio, (0, max_samples - len(audio)))
            
            print(f"   ✓ Processed audio shape: {audio.shape}")
            return True
            
        except Exception as e2:
            print(f"   ✗ Soundfile also failed: {e2}")
            return False

def main():
    """Main test function"""
    print("Testing audio file loading...")
    
    # Test RAVDESS files
    print("\n" + "="*60)
    print("Testing RAVDESS files...")
    print("="*60)
    
    ravdess_dir = "data/raw/RAVDESS/Audio_Speech_Actors_01-24"
    if os.path.exists(ravdess_dir):
        actor_folders = [d for d in os.listdir(ravdess_dir) 
                       if os.path.isdir(os.path.join(ravdess_dir, d))]
        
        if actor_folders:
            actor_path = os.path.join(ravdess_dir, actor_folders[0])
            wav_files = [f for f in os.listdir(actor_path) if f.endswith('.wav')][:3]
            
            for wav_file in wav_files:
                filepath = os.path.join(actor_path, wav_file)
                test_audio_file(filepath)
    
    # Test CREMA-D files
    print("\n" + "="*60)
    print("Testing CREMA-D files...")
    print("="*60)
    
    cremad_dir = "data/raw/CREMA-D/AudioWAV"
    if os.path.exists(cremad_dir):
        wav_files = [f for f in os.listdir(cremad_dir) if f.endswith('.wav')][:3]
        
        for wav_file in wav_files:
            filepath = os.path.join(cremad_dir, wav_file)
            test_audio_file(filepath)
    
    print("\n" + "="*60)
    print("Audio loading test completed!")
    print("="*60)
    
    # If any files failed, install soundfile
    print("\nIf you see errors, install soundfile:")
    print("pip install soundfile")

if __name__ == "__main__":
    main()