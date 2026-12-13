import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ───────── 6-class unified mapping ─────────
EMOTION_MAP = {
    'neutral': 0, 'happy': 1, 'sad': 2,
    'angry': 3, 'fear': 4, 'fearful': 4, 'disgust': 5,
    # Excluded:
    'calm': None,
    'surprised': None,
    'pleasant_surprise': None,
}
NUM_CLASSES = 6

# ───────── Feature extraction ─────────
def extract_features(path, sr=16000, duration=2.5, n_mfcc=40):
    try:
        audio, _ = librosa.load(path, sr=sr, duration=duration, mono=True)
        target = int(sr * duration)
        audio = np.pad(audio, (0, max(0, target - len(audio))))[:target]
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc,
                                    n_fft=512, hop_length=256)
        if mfcc.shape[1] > 125:
            mfcc = mfcc[:, :125]
        else:
            mfcc = np.pad(mfcc, ((0,0),(0,125-mfcc.shape[1])))
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        return torch.FloatTensor(mfcc).unsqueeze(0)
    except:
        return torch.zeros(1, 40, 125)

# ───────── Dataset wrapper ─────────
class AudioDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples   # list of (path, label)
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        return extract_features(path), label

# ───────── Model ─────────
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.pool  = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)
        self.gap   = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = self.gap(x).view(x.size(0), -1)
        return self.classifier(x)

# ───────── Build sample lists ─────────
def build_samples(project_root):
    splits_dir = project_root / "data" / "splits"
    tess_dir   = project_root / "data" / "raw" / "TESS"

    # RAVDESS — use existing splits
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df   = pd.read_csv(splits_dir / "val_split.csv")

    def rav_rows(df):
        out = []
        for _, r in df.iterrows():
            lbl = EMOTION_MAP.get(r['emotion_label'])
            if lbl is not None:
                out.append((r['file_path_audio'], lbl))
        return out

    rav_train = rav_rows(train_df)
    rav_val   = rav_rows(val_df)

    # TESS — utterance-level stratified split
    tess_map = {'angry':3, 'disgust':5, 'fear':4, 'happy':1, 'neutral':0, 'sad':2}
    tess_files, tess_labels = [], []
    for f in tess_dir.rglob("*.wav"):
        for emo, lbl in tess_map.items():
            if emo in f.stem.lower():
                tess_files.append(str(f)); tess_labels.append(lbl); break

    tess_train_f, tess_val_f, tess_train_l, tess_val_l = train_test_split(
        tess_files, tess_labels, test_size=0.20,
        stratify=tess_labels, random_state=42
    )
    tess_train = list(zip(tess_train_f, tess_train_l))
    tess_val   = list(zip(tess_val_f,   tess_val_l))

    train_samples = rav_train + tess_train
    val_samples   = rav_val   + tess_val

    print(f"Train: {len(train_samples)} | Val: {len(val_samples)}")
    return train_samples, val_samples

# ───────── Train ─────────
def main():
    project_root = Path.cwd()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)

    train_samples, val_samples = build_samples(project_root)

    train_loader = DataLoader(AudioDataset(train_samples),
                              batch_size=32, shuffle=True, num_workers=0)
    val_loader   = DataLoader(AudioDataset(val_samples),
                              batch_size=32, shuffle=False, num_workers=0)

    model = EmotionCNN(num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

    history = []          # ← ADD THIS
    best_val = 0
    EPOCHS = 15

    for epoch in range(1, EPOCHS + 1):
        # ---------- TRAIN ----------
        model.train()
        correct = total = 0
        running_train_loss = 0.0
        n_train_batches = 0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch} train"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out  = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()
            n_train_batches    += 1

            _, pred = out.max(1)
            correct += pred.eq(y).sum().item()
            total   += y.size(0)

        train_loss = running_train_loss / n_train_batches
        train_acc  = 100 * correct / total

        # ---------- VALIDATE ----------
        model.eval()
        vcorr = vtot = 0
        running_val_loss = 0.0
        n_val_batches = 0

        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Epoch {epoch} val"):
                x, y = x.to(device), y.to(device)
                out  = model(x)
                loss = criterion(out, y)

                running_val_loss += loss.item()
                n_val_batches    += 1

                _, pred = out.max(1)
                vcorr += pred.eq(y).sum().item()
                vtot  += y.size(0)

        val_loss = running_val_loss / n_val_batches
        val_acc  = 100 * vcorr / vtot

        scheduler.step(val_acc)

        print(f"Epoch {epoch}: "
              f"Train loss={train_loss:.4f} acc={train_acc:.1f}% | "
              f"Val loss={val_loss:.4f} acc={val_acc:.1f}%")

        # ---------- SAVE HISTORY ----------
        history.append({
            "epoch":      epoch,
            "train_loss": train_loss,
            "train_acc":  train_acc,
            "val_loss":   val_loss,
            "val_acc":    val_acc,
        })
        with open("history.json", "w") as f:
            json.dump(history, f, indent=2)

        # ---------- SAVE BEST MODEL ----------
        if val_acc > best_val:
            best_val = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'num_classes': NUM_CLASSES,
            }, "best_model_6class.pth")
            print(f"  ✓ Saved best_model_6class.pth (val={val_acc:.1f}%)")

    print(f"\nBest validation accuracy: {best_val:.1f}%")