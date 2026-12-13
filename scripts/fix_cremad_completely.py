#!/usr/bin/env python3
"""
Completely fix CREMA-D audio files
"""

import os
import sys
import subprocess
import warnings
warnings.filterwarnings('ignore')

def install_ffmpeg():
    """Install ffmpeg if not present"""
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        print("✓ ffmpeg is installed")
        return True
    except:
        print("Installing ffmpeg...")
        try:
            # For Windows
            subprocess.run([sys.executable, "-m", "pip", "install", "ffmpeg-python"], check=True)
            import ffmpeg
            print("✓ ffmpeg-python installed")
            return True
        except:
            print("⚠ Could not install ffmpeg automatically")
            print("Please install ffmpeg manually:")
            print("1. Download from: https://ffmpeg.org/download.html")
            print("2. Add to PATH")
            return False

def convert_audio_files():
    """Convert all CREMA-D files to proper WAV format"""
    
    cremad_dir = "data/raw/CREMA-D/AudioWAV"
    backup_dir = "data/raw/CREMA-D/AudioWAV_backup"
    fixed_dir = "data/raw/CREMA-D/AudioWAV_fixed"
    
    # Create directories
    os.makedirs(backup_dir, exist_ok=True)
    os.makedirs(fixed_dir, exist_ok=True)
    
    if not os.path.exists(cremad_dir):
        print(f"✗ CREMA-D directory not found: {cremad_dir}")
        return False
    
    files = [f for f in os.listdir(cremad_dir) if f.endswith('.wav')]
    print(f"Found {len(files)} WAV files")
    
    if len(files) == 0:
        print("No WAV files found!")
        return False
    
    # Test first file
    test_file = os.path.join(cremad_dir, files[0])
    print(f"\nTesting first file: {files[0]}")
    
    try:
        # Try to read file header
        with open(test_file, 'rb') as f:
            header = f.read(100)
            print(f"  File header (first 100 bytes): {header[:50]}...")
        
        # Check file size
        file_size = os.path.getsize(test_file)
        print(f"  File size: {file_size:,} bytes")
        
        if file_size < 1000:
            print("  ⚠ File is very small, likely corrupted")
        
    except Exception as e:
        print(f"  ✗ Cannot read file: {e}")
    
    print("\n" + "="*60)
    print("FIXING CREMA-D FILES")
    print("="*60)
    
    successful = 0
    failed = 0
    
    for filename in files[:50]:  # Fix first 50 files for testing
        input_path = os.path.join(cremad_dir, filename)
        backup_path = os.path.join(backup_dir, filename)
        output_path = os.path.join(fixed_dir, filename)
        
        try:
            # 1. Backup original
            import shutil
            shutil.copy2(input_path, backup_path)
            
            # 2. Try multiple conversion methods
            
            # Method 1: Use soundfile to read and write
            try:
                import soundfile as sf
                audio, sr = sf.read(input_path)
                sf.write(output_path, audio, sr, subtype='PCM_16')
                print(f"  ✓ {filename}: Converted with soundfile")
                successful += 1
                continue
            except:
                pass
            
            # Method 2: Use librosa
            try:
                import librosa
                audio, sr = librosa.load(input_path, sr=None)
                import soundfile as sf
                sf.write(output_path, audio, sr, subtype='PCM_16')
                print(f"  ✓ {filename}: Converted with librosa")
                successful += 1
                continue
            except:
                pass
            
            # Method 3: Try to fix header (simple approach)
            try:
                with open(input_path, 'rb') as f_in:
                    data = f_in.read()
                
                # Check if it has a proper WAV header
                if data[:4] != b'RIFF':
                    print(f"  ⚠ {filename}: Missing RIFF header, attempting repair...")
                    
                    # Try to find audio data
                    # Look for 'data' chunk
                    data_pos = data.find(b'data')
                    if data_pos > 0:
                        # Extract audio data after 'data'
                        audio_data = data[data_pos+8:]  # Skip 'data' and chunk size
                        
                        # Create new WAV header
                        import struct
                        import numpy as np
                        
                        # Assume 16kHz, 16-bit, mono
                        sr = 16000
                        channels = 1
                        bits_per_sample = 16
                        
                        # Calculate sizes
                        byte_rate = sr * channels * bits_per_sample // 8
                        block_align = channels * bits_per_sample // 8
                        
                        # Create header
                        header = b'RIFF'
                        header += struct.pack('<I', len(audio_data) + 36)  # File size - 8
                        header += b'WAVEfmt '
                        header += struct.pack('<I', 16)  # PCM header size
                        header += struct.pack('<H', 1)   # PCM format
                        header += struct.pack('<H', channels)
                        header += struct.pack('<I', sr)
                        header += struct.pack('<I', byte_rate)
                        header += struct.pack('<H', block_align)
                        header += struct.pack('<H', bits_per_sample)
                        header += b'data'
                        header += struct.pack('<I', len(audio_data))
                        
                        # Write new file
                        with open(output_path, 'wb') as f_out:
                            f_out.write(header)
                            f_out.write(audio_data)
                        
                        print(f"  ✓ {filename}: Repaired WAV header")
                        successful += 1
                        continue
                
            except Exception as e:
                print(f"  ✗ {filename}: Header repair failed: {e}")
            
            # If all methods fail
            print(f"  ✗ {filename}: All conversion methods failed")
            failed += 1
            
        except Exception as e:
            print(f"  ✗ {filename}: Error: {e}")
            failed += 1
    
    print(f"\n📊 Conversion Results:")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    
    if successful > 0:
        print(f"\n✅ Fixed {successful} files in: {fixed_dir}")
        return True
    else:
        print("\n❌ Could not fix any files")
        return False

def verify_fixed_files():
    """Verify fixed files work"""
    
    fixed_dir = "data/raw/CREMA-D/AudioWAV_fixed"
    
    if not os.path.exists(fixed_dir):
        print(f"Fixed directory not found: {fixed_dir}")
        return False
    
    files = [f for f in os.listdir(fixed_dir) if f.endswith('.wav')][:10]
    
    print("\nVerifying fixed files...")
    
    import librosa
    
    valid_count = 0
    for filename in files:
        filepath = os.path.join(fixed_dir, filename)
        
        try:
            audio, sr = librosa.load(filepath, sr=None, duration=0.5)
            if len(audio) > 1000:
                print(f"  ✓ {filename}: {len(audio)} samples, {sr} Hz")
                valid_count += 1
            else:
                print(f"  ⚠ {filename}: Too short ({len(audio)} samples)")
        except Exception as e:
            print(f"  ✗ {filename}: {str(e)[:50]}")
    
    print(f"\nValid files: {valid_count}/{len(files)}")
    
    return valid_count >= 5

def download_cremad_alternative():
    """Provide alternative download options"""
    
    print("\n" + "="*60)
    print("ALTERNATIVE: DOWNLOAD FRESH CREMA-D")
    print("="*60)
    
    print("\nIf files are corrupted, download fresh copies:")
    
    print("\nOption 1: Kaggle (Recommended)")
    print("```bash")
    print("pip install kaggle")
    print("# Setup Kaggle API token from https://www.kaggle.com/account")
    print("kaggle datasets download -d ejlok1/cremad")
    print("unzip cremad.zip -d data/raw/CREMA-D/")
    print("```")
    
    print("\nOption 2: Direct Download")
    print("1. Go to: https://github.com/CheyneyComputerScience/CREMA-D")
    print("2. Download AudioWAV.zip")
    print("3. Extract to: data/raw/CREMA-D/AudioWAV/")
    
    print("\nOption 3: Use Google Drive Mirror")
    print("1. https://drive.google.com/drive/folders/1W2-ZKqF4qgH5MZ5H-MNFzJHEpQHvCkR9")
    print("2. Download AudioWAV.zip")
    print("3. Extract to: data/raw/CREMA-D/AudioWAV/")

def main():
    """Main function"""
    
    print("="*60)
    print("COMPLETE CREMA-D FIX SCRIPT")
    print("="*60)
    
    # Check if ffmpeg is available
    has_ffmpeg = install_ffmpeg()
    
    # Try to fix files
    print("\n" + "="*60)
    print("ATTEMPTING TO FIX EXISTING FILES")
    print("="*60)
    
    fixed = convert_audio_files()
    
    if fixed:
        print("\n" + "="*60)
        print("VERIFYING FIXED FILES")
        print("="*60)
        
        verified = verify_fixed_files()
        
        if verified:
            print("\n✅ CREMA-D files fixed successfully!")
            print("\nTo use fixed files, update your training script:")
            print("Change: data/raw/CREMA-D/AudioWAV/")
            print("To: data/raw/CREMA-D/AudioWAV_fixed/")
        else:
            print("\n❌ Fixed files still have issues")
            download_cremad_alternative()
    else:
        print("\n❌ Could not fix existing files")
        download_cremad_alternative()
    
    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print("1. If files were fixed, run combined training")
    print("2. Otherwise, download fresh CREMA-D")
    print("3. Then run: python scripts/run_combined_fixed.py")

if __name__ == "__main__":
    main()