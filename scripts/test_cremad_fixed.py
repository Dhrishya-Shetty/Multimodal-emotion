"""
Test fixed CREMA-D loader
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

# Now import from the correct location
from data.cremad_fixed_loader import FixedCREMADDataset, extract_audio_soundfile

print("="*60)
print("TESTING FIXED CREMA-D LOADER")
print("="*60)

cremad_audio = Path("data/raw/CREMA-D/AudioWAV")
cremad_video = Path("data/raw/CREMA-D/VideoFLV")

# Test single file
print("\n1. Testing single file...")
test_files = list(cremad_audio.glob("*.wav"))
if test_files:
    test_file = test_files[0]
    print(f"   File: {test_file.name}")
    features = extract_audio_soundfile(str(test_file))
    print(f"   Feature shape: {features.shape}")
    print(f"   Mean: {features.mean():.4f}, Std: {features.std():.4f}")
    print(f"   ✓ Audio extraction working!")
else:
    print("   No files found!")

# Test full dataset
print("\n2. Loading balanced CREMA-D dataset...")
try:
    dataset = FixedCREMADDataset(cremad_audio, cremad_video, max_frames=4)
    print(f"   Dataset size: {len(dataset)} samples")
    
    if len(dataset) > 0:
        print("\n3. Testing sample...")
        sample = dataset[0]
        print(f"   Audio shape: {sample['audio'].shape}")
        print(f"   Visual shape: {sample['visual'].shape}")
        print(f"   Label: {sample['label']}")
        print(f"   Dataset: {sample['dataset']}")
        print("\n✓ Fixed loader working correctly!")
    else:
        print("   Dataset is empty!")
        
except Exception as e:
    print(f"   Error: {e}")

print("\n" + "="*60)
print("NEXT: Run 'python scripts/train_fixed.py'")
print("="*60)