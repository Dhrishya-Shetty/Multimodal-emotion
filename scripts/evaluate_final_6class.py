"""
Final 6-class evaluation:
- RAVDESS test split
- TESS test split
- CREMA-D (external)
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# 6-class unified mapping
EMOTION_MAP = {
    'neutral': 0, 'happy': 1, 'sad': 2,
    'angry': 3, 'fear': 4, 'fearful': 4, 'disgust': 5,
    'calm': None, 'surprised': None, 'pleasant_surprise': None,
}
EMOTION_LABELS = ['Neutral', 'Happy', 'Sad', 'Angry', 'Fear', 'Disgust']
NUM_CLASSES = 6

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

class SamplesDataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        p, l = self.samples[i]
        return extract_features(p), l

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

def evaluate(model, samples, device, name):
    loader = DataLoader(SamplesDataset(samples), batch_size=32, shuffle=False)
    preds, labels = [], []
    model.eval()
    with torch.no_grad():
        for x, y in tqdm(loader, desc=name):
            x = x.to(device)
            _, p = model(x).max(1)
            preds.extend(p.cpu().numpy()); labels.extend(y)
    acc = 100 * accuracy_score(labels, preds)
    print(f"\n{name} accuracy: {acc:.2f}%  (n={len(labels)})")
    print(classification_report(labels, preds, labels=list(range(NUM_CLASSES)),
                                target_names=EMOTION_LABELS, zero_division=0))
    return acc

def main():
    project_root = Path.cwd()
    splits_dir = project_root / "data" / "splits"
    tess_dir   = project_root / "data" / "raw" / "TESS"
    cremad_dir = project_root / "data" / "raw" / "CREMA-D" / "Audio_from_Video"
    device = torch.device('cpu')

    # Load model
    model = EmotionCNN(NUM_CLASSES).to(device)
    ckpt = torch.load("best_model_6class.pth", map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Loaded best_model_6class.pth (val={ckpt['val_acc']:.1f}%)")

    # ---- RAVDESS test ----
    test_df = pd.read_csv(splits_dir / "test_split.csv")
    rav_test = []
    for _, r in test_df.iterrows():
        lbl = EMOTION_MAP.get(r['emotion_label'])
        if lbl is not None:
            rav_test.append((r['file_path_audio'], lbl))
    print(f"RAVDESS test: {len(rav_test)}")

    # ---- TESS test (same 20% holdout seed as training) ----
    tess_map = {'angry':3, 'disgust':5, 'fear':4, 'happy':1, 'neutral':0, 'sad':2}
    tess_files, tess_labels = [], []
    for f in tess_dir.rglob("*.wav"):
        for emo, lbl in tess_map.items():
            if emo in f.stem.lower():
                tess_files.append(str(f)); tess_labels.append(lbl); break
    _, tess_test_files, _, tess_test_labels = train_test_split(
        tess_files, tess_labels, test_size=0.20,
        stratify=tess_labels, random_state=42
    )
    tess_test = list(zip(tess_test_files, tess_test_labels))
    print(f"TESS test: {len(tess_test)}")

    # ---- CREMA-D external ----
    cremad_samples = []
    cremad_map = {'ANG':3, 'DIS':5, 'FEA':4, 'HAP':1, 'NEU':0, 'SAD':2}
    for f in cremad_dir.glob("*.wav"):
        parts = f.stem.split('_')
        if len(parts) >= 3 and parts[2] in cremad_map:
            cremad_samples.append((str(f), cremad_map[parts[2]]))
    # Subsample 600 for speed
    import random
    random.seed(42); random.shuffle(cremad_samples)
    cremad_samples = cremad_samples[:600]
    print(f"CREMA-D eval: {len(cremad_samples)}")

    # Evaluate
    rav_acc   = evaluate(model, rav_test,   device, "RAVDESS test")
    tess_acc  = evaluate(model, tess_test,  device, "TESS test")
    cm_acc    = evaluate(model, cremad_samples, device, "CREMA-D external")

    print("\n" + "="*60)
    print("FINAL NUMBERS FOR THESIS")
    print("="*60)
    print(f"Validation (6-class)     : {ckpt['val_acc']:.2f}%")
    print(f"Test — RAVDESS only      : {rav_acc:.2f}%")
    print(f"Test — TESS only         : {tess_acc:.2f}%")
    print(f"Test — combined (R+T)    : {(rav_acc*len(rav_test)+tess_acc*len(tess_test))/(len(rav_test)+len(tess_test)):.2f}%")
    print(f"CREMA-D (external)       : {cm_acc:.2f}%")

if __name__ == "__main__":
    main()