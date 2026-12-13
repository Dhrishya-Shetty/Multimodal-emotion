# scripts/cross_dataset_fixed_v2.py
"""
CROSS-DATASET GENERALIZATION - FIXED VERSION
Proper class mapping and larger training data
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
# FEATURE EXTRACTION
# ============================================

def extract_features(audio_path):
    """Extract MFCC features"""
    try:
        audio, _ = librosa.load(audio_path, sr=SR, duration=DURATION, mono=True)
        target_len = int(SR * DURATION)
        
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]
        
        mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=256)
        
        if mfcc.shape[1] > 125:
            mfcc = mfcc[:, :125]
        elif mfcc.shape[1] < 125:
            pad = ((0, 0), (0, 125 - mfcc.shape[1]))
            mfcc = np.pad(mfcc, pad, mode='constant')
        
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        return torch.FloatTensor(mfcc).unsqueeze(0)
    except:
        return torch.zeros(1, 40, 125)

# ============================================
# RAVDESS DATASET (7 emotions)
# ============================================

class RAVDESSDataset(Dataset):
    def __init__(self, df, max_samples=None):
        self.df = df.reset_index(drop=True)
        if max_samples:
            self.df = self.df.head(max_samples)
        
        # RAVDESS 7 emotion mapping (calm is class 1)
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
# TESS DATASET (7 emotions, no calm)
# ============================================

class TESSDataset(Dataset):
    def __init__(self, tess_dir, max_samples=800):
        self.tess_dir = Path(tess_dir)
        self.file_list = []
        # TESS emotions (7 classes, calm missing - map to calm(1) not used)
        self.emotion_map = {'angry':4, 'disgust':6, 'fear':5, 'happy':2, 'neutral':0, 'sad':3}
        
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
# CREMA-D DATASET (6 emotions - no calm)
# ============================================

class CREMADTestDataset(Dataset):
    def __init__(self, audio_dir, max_samples=None):
        self.audio_dir = Path(audio_dir)
        self.file_list = []
        
        # CREMA-D has 6 emotions (no calm)
        self.emotion_map = {
            'ANG': 4, 'DIS': 6, 'FEA': 5,
            'HAP': 2, 'NEU': 0, 'SAD': 3
        }
        
        for audio_file in self.audio_dir.glob("*.wav"):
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
# MODEL WITH DROPOUT FOR REGULARIZATION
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
        self.dropout = nn.Dropout(0.5)
        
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
        x = self.dropout(x)
        return self.classifier(x)

# ============================================
# MAIN EXPERIMENT
# ============================================

def main():
    print("="*70)
    print("CROSS-DATASET GENERALIZATION EXPERIMENT V2")
    print("Train: RAVDESS + TESS (800 samples)")
    print("Test: CREMA-D (UNSEEN - 500 samples)")
    print("="*70)
    
    project_root = Path.cwd()
    splits_dir = project_root / "data" / "splits"
    tess_dir = project_root / "data" / "raw" / "TESS"
    cremad_audio = project_root / "data" / "raw" / "CREMA-D" / "Audio_from_Video"
    
    # Load training data (MORE samples)
    print("\n1. Loading RAVDESS...")
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    
    ravdess_train = RAVDESSDataset(train_df, max_samples=800)
    ravdess_val = RAVDESSDataset(val_df, max_samples=150)
    
    print("2. Loading TESS...")
    tess_dataset = TESSDataset(tess_dir, max_samples=800)
    
    # Split TESS
    tess_size = len(tess_dataset)
    tess_train_size = int(0.8 * tess_size)
    tess_val_size = tess_size - tess_train_size
    tess_train, tess_val = torch.utils.data.random_split(tess_dataset, [tess_train_size, tess_val_size])
    
    # Combine training data
    from torch.utils.data import ConcatDataset
    train_dataset = ConcatDataset([ravdess_train, tess_train])
    val_dataset = ConcatDataset([ravdess_val, tess_val])
    
    print(f"\n3. Training Set: {len(train_dataset)} samples (RAVDESS + TESS)")
    print(f"   Validation Set: {len(val_dataset)} samples")
    
    # Load CREMA-D test
    print("\n4. Loading CREMA-D Test Set...")
    cremad_test = CREMADTestDataset(cremad_audio, max_samples=500)
    print(f"   Test Set: {len(cremad_test)} samples (UNSEEN)")
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(cremad_test, batch_size=32, shuffle=False, num_workers=0)
    
    # Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n5. Using device: {device}")
    
    model = EmotionCNN(num_classes=7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.CrossEntropyLoss()
    
    # Training
    print("\n6. Training on RAVDESS + TESS...\n")
    best_val_acc = 0
    
    for epoch in range(20):
        model.train()
        correct, total = 0, 0
        train_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/20")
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
        scheduler.step(val_acc)
        
        print(f"Epoch {epoch+1}: Train={train_acc:.1f}%, Val={val_acc:.1f}%, Loss={train_loss/len(train_loader):.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print(f"   ✓ Saved model (val_acc: {val_acc:.1f}%)")
    
    # ============================================
    # CROSS-DATASET TEST ON CREMA-D
    # ============================================
    
    print("\n" + "="*70)
    print("CROSS-DATASET GENERALIZATION TEST")
    print("Testing on CREMA-D (model never saw this dataset)")
    print("="*70)
    
    # Load best model
    model.load_state_dict(torch.load("best_model.pth", map_location=device))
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
    print(f"   ✅ Training (RAVDESS+TESS) Best Val Acc: {best_val_acc:.1f}%")
    print(f"   🎯 CROSS-DATASET (CREMA-D) Acc: {cremad_acc:.1f}%")
    print(f"   {'='*50}")
    
    # Classification Report (CREMA-D has 6 classes, but we need to map)
    # CREMA-D emotions present: neutral(0), sad(3), happy(2), angry(4), fear(5), disgust(6)
    # calm(1) is not present in CREMA-D
    cremad_emotions = ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']
    cremad_labels_present = [0, 2, 3, 4, 5, 6]
    
    # Filter predictions to only CREMA-D classes
    filtered_preds = []
    filtered_labels = []
    for p, l in zip(all_preds, all_labels):
        if l in cremad_labels_present:
            filtered_preds.append(p)
            filtered_labels.append(l)
    
    # Remap to 0-5 for report
    remap = {0:0, 2:1, 3:2, 4:3, 5:4, 6:5}
    remapped_preds = [remap[p] for p in filtered_preds if p in remap]
    remapped_labels = [remap[l] for l in filtered_labels]
    
    print("\n📈 Classification Report on CREMA-D (6 emotions):")
    print(classification_report(remapped_labels, remapped_preds, target_names=cremad_emotions))
    
    # Confusion Matrix
    cm = confusion_matrix(remapped_labels, remapped_preds)
    print("\n📊 Confusion Matrix:")
    print(cm)
    
    # Interpretation for Thesis
    print("\n" + "="*70)
    print("THESIS STATEMENT")
    print("="*70)
    
    if cremad_acc >= 55:
        print(f"✅ EXCELLENT! Model achieves {cremad_acc:.1f}% on unseen CREMA-D")
        print("   → Strong cross-dataset generalization demonstrated!")
        print("   → Model learns emotion representations that transcend dataset biases")
    elif cremad_acc >= 45:
        print(f"✓ GOOD! Model achieves {cremad_acc:.1f}% on unseen CREMA-D")
        print("   → Cross-dataset generalization capability validated")
        print("   → Performance gap of {best_val_acc - cremad_acc:.1f}% indicates dataset shift")
    else:
        print(f"⚠ FAIR: Model achieves {cremad_acc:.1f}% on CREMA-D")
        print("   → Domain adaptation techniques could further improve generalization")
    
    return cremad_acc, best_val_acc

if __name__ == "__main__":
    cremad_acc, val_acc = main()
    print(f"\n🎯 Final Results: Validation={val_acc:.1f}%, CREMA-D={cremad_acc:.1f}%")