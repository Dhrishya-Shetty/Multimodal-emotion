# scripts/repair_cremad.py
"""
Test different methods to load CREMA-D audio
"""
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def test_load_methods():
    """Test 3 different loading methods"""
    
    test_file = Path("data/raw/CREMA-D/AudioWAV/1001_DFA_ANG_XX.wav")
    
    if not test_file.exists():
        print(f"File not found: {test_file}")
        return
    
    print("="*60)
    print("TESTING CREMA-D LOADING METHODS")
    print("="*60)
    print(f"\nFile: {test_file.name}\n")
    
    # Method 1: Librosa (current - failing)
    print("1. Librosa (current):")
    try:
        import librosa
        audio, sr = librosa.load(test_file, sr=16000, duration=2.5)
        print(f"   ✓ Success! Shape: {audio.shape}, Mean: {audio.mean():.4f}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
    
    # Method 2: SoundFile
    print("\n2. SoundFile:")
    try:
        import soundfile as sf
        audio, sr = sf.read(test_file, dtype='float32')
        print(f"   ✓ Success! Shape: {audio.shape}, SR: {sr}")
        
        # Convert to mono if needed
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
            print(f"   ✓ Converted to mono: {audio.shape}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
    
    # Method 3: Scipy
    print("\n3. Scipy:")
    try:
        from scipy.io import wavfile
        sr, audio = wavfile.read(test_file)
        print(f"   ✓ Success! Shape: {audio.shape}, SR: {sr}")
        
        # Convert to float
        audio = audio.astype(np.float32) / 32768.0
        print(f"   ✓ Converted to float: mean={audio.mean():.4f}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
    
    # Method 4: Pydub
    print("\n4. Pydub:")
    try:
        from pydub import AudioSegment
        audio_seg = AudioSegment.from_wav(test_file)
        audio = np.array(audio_seg.get_array_of_samples()).astype(np.float32)
        audio = audio / 32768.0
        if audio_seg.channels > 1:
            audio = audio.reshape(-1, audio_seg.channels).mean(axis=1)
        print(f"   ✓ Success! Shape: {audio.shape}, Duration: {len(audio)/audio_seg.frame_rate:.2f}s")
    except Exception as e:
        print(f"   ✗ Failed: {e}")

if __name__ == "__main__":
    # Install missing packages
    print("Installing required packages...")
    import subprocess
    subprocess.run(["pip", "install", "pydub", "soundfile", "scipy", "ffmpeg-python"], 
                   capture_output=True)
    
    test_load_methods()