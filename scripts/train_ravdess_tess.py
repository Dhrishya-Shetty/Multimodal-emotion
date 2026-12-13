"""
TRAIN ON RAVDESS + TESS ONLY
Both datasets are verified working
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
SR = 16000
DURATION = 2.5
N_MFCC = 40
BATCH_SIZE = 32
EPOCHS = 15

# ============================================
# FIXED AUDIO FEATURE EXTRACTION
# ============================================

def extract_features(audio_path):
    """Extract MFCC features with fixed size"""
    try:
        audio, _ = librosa.load(audio_path, sr=SR, duration=DURATION, mono=True)
        target_len = int(SR * DURATION)
        
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]
        
        mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=256)
        
        # Fix time dimension to 125
        if mfcc.shape[1] > 125:
            mfcc = mfcc[:, :125]
        elif mfcc.shape[1] < 125:
            pad = ((0, 0), (0, 125 - mfcc.shape[1]))
            mfcc = np.pad(mfcc, pad, mode='constant')
        
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        return torch.FloatTensor(mfcc).unsqueeze(0)  # [1, 40, 125]
    except:
        return torch.zeros(1, N_MFCC, 125)

# ============================================
# RAVDESS DATASET
# ============================================

class RAVDESSDataset(Dataset):
    def __init__(self, df, max_samples=None):
        self.df = df.reset_index(drop=True)
        if max_samples:
            self.df = self.df.head(max_samples)
        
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
# TESS DATASET (Working - 86% accuracy previously)
# ============================================

class TESSDataset(Dataset):
    def __init__(self, tess_dir, max_samples=1000):
        self.tess_dir = Path(tess_dir)
        self.file_list = []
        
        self.emotion_map = {
            'angry': 4, 'disgust': 6, 'fear': 5,
            'happy': 2, 'neutral': 0, 'sad': 3
        }
        
        # Scan TESS directory
        for audio_file in self.tess_dir.rglob("*.wav"):
            if len(self.file_list) >= max_samples:
                break
            for emotion, label in self.emotion_map.items():
                if emotion in audio_file.stem.lower():
                    self.file_list.append((str(audio_file), label))
                    break
        
        print(f"TESS: Loaded {len(self.file_list)} samples")
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        path, label = self.file_list[idx]
        audio = extract_features(path)
        return audio, label

# ============================================
# SIMPLE CNN MODEL
# ============================================

class EmotionCNN(nn.Module):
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
        
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = self.gap(x).view(x.size(0), -1)
        return self.classifier(x)

# ============================================
# TRAINING FUNCTION
# ============================================

def train():
    print("="*70)
    print("EMOTION RECOGNITION - RAVDESS + TESS")
    print("="*70)
    
    project_root = Path.cwd()
    splits_dir = project_root / "data" / "splits"
    tess_dir = project_root / "data" / "raw" / "TESS"
    
    # Check if TESS exists
    if not tess_dir.exists():
        print(f"❌ TESS not found at {tess_dir}")
        print("Training on RAVDESS only...")
    
    # Load RAVDESS
    print("\n1. Loading RAVDESS...")
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    test_df = pd.read_csv(splits_dir / "test_split.csv")
    
    ravdess_train = RAVDESSDataset(train_df, max_samples=500)
    ravdess_val = RAVDESSDataset(val_df, max_samples=100)
    ravdess_test = RAVDESSDataset(test_df, max_samples=100)
    
    print(f"   Train: {len(ravdess_train)}, Val: {len(ravdess_val)}, Test: {len(ravdess_test)}")
    
    # Load TESS if available
    if tess_dir.exists():
        print("\n2. Loading TESS...")
        tess_dataset = TESSDataset(tess_dir, max_samples=800)
        
        # Split TESS
        train_size = int(0.8 * len(tess_dataset))
        val_size = len(tess_dataset) - train_size
        tess_train, tess_val = torch.utils.data.random_split(tess_dataset, [train_size, val_size])
        print(f"   Train: {len(tess_train)}, Val: {len(tess_val)}")
    else:
        tess_train, tess_val = None, None
    
    # Combine datasets
    from torch.utils.data import ConcatDataset
    
    if tess_train:
        train_dataset = ConcatDataset([ravdess_train, tess_train])
        val_dataset = ConcatDataset([ravdess_val, tess_val])
        print(f"\n3. Combined Dataset (RAVDESS + TESS):")
    else:
        train_dataset = ravdess_train
        val_dataset = ravdess_val
        print(f"\n3. Dataset (RAVDESS only):")
    
    print(f"   Total Train: {len(train_dataset)} samples")
    print(f"   Total Val: {len(val_dataset)} samples")
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(ravdess_test, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n4. Using device: {device}")
    
    model = EmotionCNN(num_classes=7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.CrossEntropyLoss()
    
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training loop
    best_acc = 0
    print("\n5. Training started...\n")
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_correct, train_total = 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            _, pred = output.max(1)
            train_total += target.size(0)
            train_correct += pred.eq(target).sum().item()
            
            pbar.set_postfix({'acc': f'{100.*train_correct/train_total:.1f}%'})
        
        train_acc = 100 * train_correct / train_total
        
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
        scheduler.step(val_acc)
        
        print(f"Epoch {epoch+1}: Train={train_acc:.1f}%, Val={val_acc:.1f}%, LR={optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = project_root / "experiments" / "ravdess_tess" / "best_model.pth"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"   ✓ Saved model (val_acc: {val_acc:.1f}%)")
        
        # Early stopping
        if val_acc > 75 and epoch > 5:
            print(f"\n🎯 Excellent accuracy reached! Stopping early.")
            break
    
    # Final test evaluation
    print("\n" + "="*70)
    print("FINAL TEST EVALUATION")
    print("="*70)
    
    model.eval()
    test_correct, test_total = 0, 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, pred = output.max(1)
            test_total += target.size(0)
            test_correct += pred.eq(target).sum().item()
    
    test_acc = 100 * test_correct / test_total if test_total > 0 else 0
    
    print(f"\n📊 RAVDESS Test Accuracy: {test_acc:.1f}%")
    print(f"📊 Best Validation Accuracy: {best_acc:.1f}%")
    
    print("\n" + "="*70)
    print(f"✅ TRAINING COMPLETE!")
    print(f"🎯 Final Result: {best_acc:.1f}% validation, {test_acc:.1f}% test")
    print("="*70)
    
    return best_acc, test_acc

if __name__ == "__main__":
    val_acc, test_acc = train()
    print(f"\n🎯 Final Results: Val={val_acc:.1f}%, Test={test_acc:.1f}%")