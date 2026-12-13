"""
Train on RAVDESS + Working CREMA-D subset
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

def extract_features(audio_path, sr=16000, duration=2.5, n_mfcc=40):
    """Simple audio feature extraction that works"""
    try:
        audio, _ = librosa.load(audio_path, sr=sr, duration=duration, mono=True)
        if len(audio) == 0:
            return torch.zeros(n_mfcc, 125)
        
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
        return torch.FloatTensor(mfcc)
    except Exception as e:
        return torch.zeros(n_mfcc, 125)

class RAVDESSDataset(Dataset):
    def __init__(self, df, max_samples=500):
        self.df = df.reset_index(drop=True).head(max_samples)
        self.emotion_map = {'neutral':0, 'calm':1, 'happy':2, 'sad':3, 'angry':4, 'fearful':5, 'disgust':6, 'surprised':2}
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio = extract_features(row['file_path_audio'])
        label = self.emotion_map.get(row['emotion_label'], 0)
        return audio.unsqueeze(0), label

class CREMADSimpleDataset(Dataset):
    """Simple CREMA-D loader - only works with readable files"""
    def __init__(self, audio_dir, max_samples=300):
        self.audio_dir = Path(audio_dir)
        self.file_list = []
        self.emotion_map = {'ANG':4, 'DIS':6, 'FEA':5, 'HAP':2, 'NEU':0, 'SAD':3}
        
        # Test each file and keep only readable ones
        print(f"Scanning {audio_dir} for readable files...")
        for f in list(self.audio_dir.glob("*.wav"))[:max_samples]:
            try:
                # Test if file can be read
                test_audio, _ = librosa.load(f, duration=0.5, mono=True)
                if len(test_audio) > 0:
                    parts = f.stem.split('_')
                    if len(parts) >= 3 and parts[2] in self.emotion_map:
                        self.file_list.append((str(f), self.emotion_map[parts[2]]))
            except:
                continue
        
        print(f"CREMA-D: Loaded {len(self.file_list)} readable samples")
        
        # Balance classes
        from collections import Counter
        labels = [l for _, l in self.file_list]
        print(f"Class distribution: {Counter(labels)}")
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        path, label = self.file_list[idx]
        audio = extract_features(path)
        return audio.unsqueeze(0), label

def train():
    print("="*60)
    print("TRAINING ON WORKING DATA")
    print("="*60)
    
    project_root = Path.cwd()
    splits_dir = project_root / "data" / "splits"
    
    # Load RAVDESS
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    
    ravdess_train = RAVDESSDataset(train_df, max_samples=500)
    ravdess_val = RAVDESSDataset(val_df, max_samples=100)
    print(f"\nRAVDESS: Train={len(ravdess_train)}, Val={len(ravdess_val)}")
    
    # Try CREMA-D from different possible locations
    cremad_paths = [
        project_root / "data" / "raw" / "CREMA-D" / "AudioWAV",
        project_root / "data" / "raw" / "CREMA-D_minimal" / "AudioWAV",
    ]
    
    cremad_train = None
    for path in cremad_paths:
        if path.exists():
            print(f"\nTrying CREMA-D from: {path}")
            try:
                cremad_full = CREMADSimpleDataset(path, max_samples=200)
                if len(cremad_full) > 0:
                    train_size = int(0.8 * len(cremad_full))
                    val_size = len(cremad_full) - train_size
                    cremad_train, cremad_val = torch.utils.data.random_split(cremad_full, [train_size, val_size])
                    print(f"CREMA-D: Train={len(cremad_train)}, Val={len(cremad_val)}")
                    break
            except Exception as e:
                print(f"Failed: {e}")
                continue
    
    # Combine datasets
    from torch.utils.data import ConcatDataset
    
    if cremad_train and len(cremad_train) > 0:
        train_dataset = ConcatDataset([ravdess_train, cremad_train])
        val_dataset = ConcatDataset([ravdess_val, cremad_val])
        print(f"\nCombined: Train={len(train_dataset)}, Val={len(val_dataset)}")
    else:
        train_dataset = ravdess_train
        val_dataset = ravdess_val
        print(f"\nUsing RAVDESS only: Train={len(train_dataset)}, Val={len(val_dataset)}")
    
    def collate_fn(batch):
        audios = torch.stack([item[0] for item in batch])
        labels = torch.tensor([item[1] for item in batch])
        return audios, labels
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
    
    # Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    model = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, 7)
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    for epoch in range(15):
        model.train()
        correct, total = 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/15")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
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
        print(f"Epoch {epoch+1}: Train={train_acc:.1f}%, Val={val_acc:.1f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = project_root / "experiments" / "combined_audio" / "working_model.pth"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"   ✓ Saved (val_acc: {val_acc:.1f}%)")
    
    print(f"\n✅ Best Validation Accuracy: {best_acc:.1f}%")
    return best_acc

if __name__ == "__main__":
    acc = train()
    print(f"\n🎯 FINAL RESULT: {acc:.1f}%")