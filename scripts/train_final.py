"""
FINAL EMOTION RECOGNITION TRAINING - FIXED
RAVDESS + CREMA-D Combined with consistent feature sizes
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================
# FIXED AUDIO FEATURE EXTRACTION
# ============================================

def extract_features(audio_path, sr=16000, duration=2.5, n_mfcc=40, fixed_time_steps=125):
    """Extract MFCC features with FIXED time dimension"""
    try:
        # Load audio
        try:
            audio, orig_sr = sf.read(audio_path, dtype='float32')
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            if orig_sr != sr:
                audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
        except:
            audio, _ = librosa.load(audio_path, sr=sr, duration=duration, mono=True)
        
        # Pad/trim to exactly fixed length
        target_len = int(sr * duration)
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]
        
        # Extract MFCC - ensure fixed time dimension
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=512, hop_length=256)
        
        # FIX: Pad or trim the time dimension to fixed size
        current_time = mfcc.shape[1]
        if current_time < fixed_time_steps:
            # Pad with zeros
            pad_width = ((0, 0), (0, fixed_time_steps - current_time))
            mfcc = np.pad(mfcc, pad_width, mode='constant')
        elif current_time > fixed_time_steps:
            # Trim
            mfcc = mfcc[:, :fixed_time_steps]
        
        # Normalize
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        
        return torch.FloatTensor(mfcc)  # [n_mfcc, fixed_time_steps]
        
    except Exception as e:
        print(f"Error: {e}")
        return torch.zeros(n_mfcc, fixed_time_steps)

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
        return audio.unsqueeze(0), label  # [1, n_mfcc, time]

# ============================================
# CREMA-D DATASET
# ============================================

class CREMADDataset(Dataset):
    def __init__(self, audio_dir, samples_per_emotion=150):
        self.audio_dir = Path(audio_dir)
        self.file_list = []
        
        self.emotion_map = {
            'ANG': 4, 'DIS': 6, 'FEA': 5,
            'HAP': 2, 'NEU': 0, 'SAD': 3
        }
        
        # Collect balanced samples
        emotion_samples = {e: [] for e in self.emotion_map.values()}
        
        for f in self.audio_dir.glob("*.wav"):
            parts = f.stem.split('_')
            if len(parts) >= 3 and parts[2] in self.emotion_map:
                emotion = self.emotion_map[parts[2]]
                if len(emotion_samples[emotion]) < samples_per_emotion:
                    emotion_samples[emotion].append(f)
        
        for emotion, files in emotion_samples.items():
            for f in files:
                self.file_list.append((str(f), emotion))
        
        print(f"CREMA-D: Loaded {len(self.file_list)} samples")
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        path, label = self.file_list[idx]
        audio = extract_features(path)
        return audio.unsqueeze(0), label

# ============================================
# SIMPLE CNN MODEL
# ============================================

class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        # Input: [batch, 1, 40, 125]
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # After 3 poolings: 40/8=5, 125/8=15
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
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
        x = self.global_pool(x).view(x.size(0), -1)
        return self.classifier(x)

# ============================================
# TRAINING FUNCTION
# ============================================

def train():
    print("="*60)
    print("EMOTION RECOGNITION TRAINING")
    print("RAVDESS + CREMA-D")
    print("="*60)
    
    project_root = Path.cwd()
    splits_dir = project_root / "data" / "splits"
    
    # Load RAVDESS
    print("\n1. Loading RAVDESS...")
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    
    ravdess_train = RAVDESSDataset(train_df, max_samples=500)
    ravdess_val = RAVDESSDataset(val_df, max_samples=100)
    print(f"   Train: {len(ravdess_train)}, Val: {len(ravdess_val)}")
    
    # Load CREMA-D
    print("\n2. Loading CREMA-D...")
    cremad_audio = project_root / "data" / "raw" / "CREMA-D" / "AudioWAV"
    
    if cremad_audio.exists():
        cremad_full = CREMADDataset(cremad_audio, samples_per_emotion=150)
        train_size = int(0.8 * len(cremad_full))
        val_size = len(cremad_full) - train_size
        cremad_train, cremad_val = torch.utils.data.random_split(cremad_full, [train_size, val_size])
        print(f"   Train: {len(cremad_train)}, Val: {len(cremad_val)}")
    else:
        print("   CREMA-D not found - using RAVDESS only")
        cremad_train, cremad_val = None, None
    
    # Combine datasets
    from torch.utils.data import ConcatDataset
    
    if cremad_train:
        train_dataset = ConcatDataset([ravdess_train, cremad_train])
        val_dataset = ConcatDataset([ravdess_val, cremad_val])
    else:
        train_dataset = ravdess_train
        val_dataset = ravdess_val
    
    print(f"\n3. Combined Dataset:")
    print(f"   Total Train: {len(train_dataset)} samples")
    print(f"   Total Val: {len(val_dataset)} samples")
    
    # Dataloaders with custom collate
    def collate_fn(batch):
        """Custom collate to handle variable sizes"""
        audios = torch.stack([item[0] for item in batch])
        labels = torch.tensor([item[1] for item in batch])
        return audios, labels
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, 
                              collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)
    
    # Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n4. Using device: {device}")
    
    model = EmotionCNN(num_classes=7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    best_acc = 0
    print("\n5. Training started...\n")
    
    for epoch in range(15):
        # Training
        model.train()
        train_correct, train_total = 0, 0
        train_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/15")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, pred = output.max(1)
            train_total += target.size(0)
            train_correct += pred.eq(target).sum().item()
            
            current_acc = 100. * train_correct / train_total
            pbar.set_postfix({'loss': f'{loss.item():.3f}', 'acc': f'{current_acc:.1f}%'})
        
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
            save_path = project_root / "experiments" / "combined_audio" / "best_model.pth"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"   ✓ Saved model (val_acc: {val_acc:.1f}%)")
        
        # Early stopping if good enough
        if val_acc > 70 and epoch > 5:
            print(f"\n🎯 Target accuracy reached! ({val_acc:.1f}%)")
            break
    
    print("\n" + "="*60)
    print(f"✅ TRAINING COMPLETE!")
    print(f"📊 Best Validation Accuracy: {best_acc:.1f}%")
    print("="*60)
    
    return best_acc

if __name__ == "__main__":
    acc = train()
    print(f"\n🎯 Final Result: {acc:.1f}% accuracy on validation set")