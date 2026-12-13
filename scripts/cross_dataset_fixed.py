"""
CROSS-DATASET GENERALIZATION - USING EXTRACTED AUDIO FROM VIDEOS
Train: RAVDESS + TESS
Test: CREMA-D (using audio extracted from MP4 videos)
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
SR = 16000
DURATION = 2.5
N_MFCC = 40

# ============================================
# FEATURE EXTRACTION (UNIFIED)
# ============================================

def extract_features(audio_path, sr=16000, duration=2.5, n_mfcc=40):
    """Extract MFCC from ANY audio file"""
    try:
        audio, _ = librosa.load(audio_path, sr=sr, duration=duration, mono=True)
        target_len = int(sr * duration)
        
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]
        
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=512, hop_length=256)
        
        # Fix time dimension
        if mfcc.shape[1] > 125:
            mfcc = mfcc[:, :125]
        elif mfcc.shape[1] < 125:
            pad = ((0, 0), (0, 125 - mfcc.shape[1]))
            mfcc = np.pad(mfcc, pad, mode='constant')
        
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        return torch.FloatTensor(mfcc).unsqueeze(0)  # [1, 40, 125]
    except:
        return torch.zeros(1, 40, 125)

# ============================================
# RAVDESS DATASET
# ============================================

class RAVDESSDataset(Dataset):
    def __init__(self, df, max_samples=400):
        self.df = df.reset_index(drop=True).head(max_samples)
        self.emotion_map = {
            'neutral': 0, 'calm': 1, 'happy': 2, 'sad': 3,
            'angry': 4, 'fearful': 5, 'disgust': 6, 'surprised': 2
        }
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio = extract_features(row['file_path_audio'])
        label = self.emotion_map.get(row['emotion_label'], 0)
        return audio, label

# ============================================
# TESS DATASET
# ============================================

class TESSDataset(Dataset):
    def __init__(self, tess_dir, max_samples=400):
        self.tess_dir = Path(tess_dir)
        self.file_list = []
        self.emotion_map = {'angry':4, 'disgust':6, 'fear':5, 'happy':2, 'neutral':0, 'sad':3}
        
        for audio_file in self.tess_dir.rglob("*.wav"):
            if len(self.file_list) >= max_samples:
                break
            for emotion, label in self.emotion_map.items():
                if emotion in audio_file.stem.lower():
                    self.file_list.append((str(audio_file), label))
                    break
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        path, label = self.file_list[idx]
        audio = extract_features(path)
        return audio, label

# ============================================
# CREMA-D DATASET (Using extracted audio from videos)
# ============================================

class CREMADTestDataset(Dataset):
    def __init__(self, audio_dir, max_samples=None):
        self.audio_dir = Path(audio_dir)
        self.file_list = []
        
        self.emotion_map = {
            'ANG': 4, 'DIS': 6, 'FEA': 5,
            'HAP': 2, 'NEU': 0, 'SAD': 3
        }
        
        for audio_file in self.audio_dir.glob("*.wav"):
            # Extract emotion from filename
            parts = audio_file.stem.split('_')
            if len(parts) >= 3 and parts[2] in self.emotion_map:
                self.file_list.append((str(audio_file), self.emotion_map[parts[2]]))
        
        if max_samples and len(self.file_list) > max_samples:
            import random
            self.file_list = random.sample(self.file_list, max_samples)
        
        print(f"CREMA-D: Loaded {len(self.file_list)} test samples")
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        path, label = self.file_list[idx]
        audio = extract_features(path)
        return audio, label

# ============================================
# MODEL (Simpler for faster training)
# ============================================

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = self.gap(x).view(x.size(0), -1)
        return self.fc(x)

# ============================================
# MAIN EXPERIMENT
# ============================================

def main():
    print("="*70)
    print("CROSS-DATASET GENERALIZATION EXPERIMENT")
    print("Train: RAVDESS + TESS")
    print("Test: CREMA-D (Audio from MP4 videos)")
    print("="*70)
    
    project_root = Path.cwd()
    splits_dir = project_root / "data" / "splits"
    tess_dir = project_root / "data" / "raw" / "TESS"
    cremad_audio = project_root / "data" / "raw" / "CREMA-D" / "Audio_from_Video"
    
    # Check if extracted audio exists
    if not cremad_audio.exists():
        print(f"\n❌ CREMA-D extracted audio not found at: {cremad_audio}")
        print("Run first: python scripts/extract_cremad_audio_from_video.py")
        return
    
    # Load training data
    print("\n1. Loading RAVDESS...")
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    
    ravdess_train = RAVDESSDataset(train_df, max_samples=400)
    ravdess_val = RAVDESSDataset(val_df, max_samples=100)
    
    print("2. Loading TESS...")
    tess_dataset = TESSDataset(tess_dir, max_samples=400)
    
    # Combine training data
    from torch.utils.data import ConcatDataset
    train_dataset = ConcatDataset([ravdess_train, tess_dataset])
    val_dataset = ravdess_val
    
    print(f"\n3. Training Set: {len(train_dataset)} samples (RAVDESS + TESS)")
    print(f"   Validation Set: {len(val_dataset)} samples")
    
    # Load CREMA-D test
    print("\n4. Loading CREMA-D Test Set...")
    cremad_test = CREMADTestDataset(cremad_audio, max_samples=600)
    print(f"   Test Set: {len(cremad_test)} samples (UNSEEN)")
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(cremad_test, batch_size=32, shuffle=False, num_workers=0)
    
    # Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n5. Using device: {device}")
    
    model = SimpleCNN(num_classes=7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # Training
    print("\n6. Training on RAVDESS + TESS...\n")
    best_val_acc = 0
    
    for epoch in range(12):
        model.train()
        correct, total = 0, 0
        train_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/12")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, pred = output.max(1)
            total += target.size(0)
            correct += pred.eq(target).sum().item()
            pbar.set_postfix({'acc': f'{100.*correct/total:.1f}%'})
        
        train_acc = 100 * correct / total
        
        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                _, pred = output.max(1)
                val_total += target.size(0)
                val_correct += pred.eq(target).sum().item()
        
        val_acc = 100 * val_correct / val_total if val_total > 0 else 0
        print(f"Epoch {epoch+1}: Train={train_acc:.1f}%, Val={val_acc:.1f}%, Loss={train_loss/len(train_loader):.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
    
    # ============================================
    # CROSS-DATASET TEST ON CREMA-D
    # ============================================
    
    print("\n" + "="*70)
    print("CROSS-DATASET GENERALIZATION TEST")
    print("Testing on CREMA-D (model never saw this dataset)")
    print("="*70)
    
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="Testing on CREMA-D"):
            data = data.to(device)
            output = model(data)
            _, pred = output.max(1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.numpy())
    
    cremad_acc = accuracy_score(all_labels, all_preds) * 100
    
    print(f"\n📊 RESULTS SUMMARY:")
    print(f"   {'='*50}")
    print(f"   ✅ Training (RAVDESS+TESS) Val Acc: {best_val_acc:.1f}%")
    print(f"   🎯 CROSS-DATASET (CREMA-D) Acc: {cremad_acc:.1f}%")
    print(f"   {'='*50}")
    
    # Classification Report
    emotion_names = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fear', 'disgust']
    print("\n📈 Classification Report on CREMA-D:")
    print(classification_report(all_labels, all_preds, target_names=emotion_names))
    
    # Interpretation
    print("\n" + "="*70)
    print("THESIS STATEMENT")
    print("="*70)
    
    if cremad_acc >= 60:
        print(f"✅ EXCELLENT! Model achieves {cremad_acc:.1f}% on unseen CREMA-D")
        print("   → Strong cross-dataset generalization demonstrated!")
    elif cremad_acc >= 50:
        print(f"✓ GOOD! Model achieves {cremad_acc:.1f}% on unseen CREMA-D")
        print("   → Generalization capability validated!")
    else:
        print(f"⚠ FAIR: Model achieves {cremad_acc:.1f}% on CREMA-D")
        print("   → Domain adaptation needed for full generalization")
    
    return cremad_acc

if __name__ == "__main__":
    acc = main()
    print(f"\n🎯 Final Cross-Dataset Accuracy: {acc:.1f}%")