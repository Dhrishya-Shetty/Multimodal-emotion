"""
Regenerate Figure 8 — REAL validation confusion matrix (6 classes)
Runs the retrained 6-class model on the validation set.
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
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 6-CLASS UNIFIED MAPPING (calm and surprise removed)
# ─────────────────────────────────────────────
EMOTION_MAP = {
    'neutral': 0,
    'happy': 1,
    'sad': 2,
    'angry': 3,
    'fear': 4,
    'fearful': 4,              # RAVDESS alias
    'disgust': 5,
    # excluded:
    'calm': None,
    'surprised': None,
    'pleasant_surprise': None,
}
EMOTION_LABELS = ['Neutral', 'Happy', 'Sad', 'Angry', 'Fear', 'Disgust']
NUM_CLASSES = 6

# ─────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────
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
            mfcc = np.pad(mfcc, ((0, 0), (0, 125 - mfcc.shape[1])))
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        return torch.FloatTensor(mfcc).unsqueeze(0)     # [1, 40, 125]
    except Exception as e:
        return torch.zeros(1, 40, 125)

# ─────────────────────────────────────────────
# MODEL (matches retrain_6class.py)
# ─────────────────────────────────────────────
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
        self.gap   = nn.AdaptiveAvgPool2d((1, 1))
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

# ─────────────────────────────────────────────
# BUILD VALIDATION SAMPLES (RAVDESS + TESS)
# ─────────────────────────────────────────────
def build_val_samples(project_root):
    splits_dir = project_root / "data" / "splits"
    tess_dir   = project_root / "data" / "raw" / "TESS"

    val_samples = []

    # RAVDESS validation split
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    for _, r in val_df.iterrows():
        lbl = EMOTION_MAP.get(r['emotion_label'])
        if lbl is not None:
            val_samples.append((r['file_path_audio'], lbl, 'RAVDESS'))

    # TESS validation split (same seed/size as retrain_6class.py)
    tess_map = {'angry': 3, 'disgust': 5, 'fear': 4,
                'happy': 1, 'neutral': 0, 'sad': 2}
    tess_files, tess_labels = [], []
    for f in tess_dir.rglob("*.wav"):
        for emo, lbl in tess_map.items():
            if emo in f.stem.lower():
                tess_files.append(str(f))
                tess_labels.append(lbl)
                break

    _, tess_val_f, _, tess_val_l = train_test_split(
        tess_files, tess_labels,
        test_size=0.20, stratify=tess_labels, random_state=42
    )
    for f, l in zip(tess_val_f, tess_val_l):
        val_samples.append((f, l, 'TESS'))

    print(f"Validation samples: {len(val_samples)}")
    from collections import Counter
    print("Class distribution:", Counter([s[1] for s in val_samples]))
    return val_samples

# ─────────────────────────────────────────────
# SIMPLE DATASET WRAPPER
# ─────────────────────────────────────────────
class ValDataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label, src = self.samples[i]
        return extract_features(path), label

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    project_root = Path.cwd()
    device = torch.device('cpu')

    # 1. Build validation samples
    val_samples = build_val_samples(project_root)

    # 2. Load the retrained 6-class checkpoint
    ckpt_path = Path("best_model_6class.pth")
    if not ckpt_path.exists():
        print("ERROR: best_model_6class.pth not found.")
        print("Run: python scripts/retrain_6class.py")
        return
    ckpt = torch.load(ckpt_path, map_location=device)
    model = EmotionCNN(NUM_CLASSES).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded best_model_6class.pth (recorded val acc = {ckpt['val_acc']:.1f}%)")

    # 3. Run predictions
    loader = DataLoader(ValDataset(val_samples), batch_size=16,
                        shuffle=False, num_workers=0)
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Evaluating"):
            x = x.to(device)
            _, p = model(x).max(1)
            all_preds.extend(p.cpu().numpy())
            all_labels.extend(y.numpy())

    # 4. Metrics
    from sklearn.metrics import accuracy_score
    acc = 100 * accuracy_score(all_labels, all_preds)
    print(f"\nActual validation accuracy: {acc:.2f}%  (n={len(all_labels)})")
    print(classification_report(all_labels, all_preds,
                                labels=list(range(NUM_CLASSES)),
                                target_names=EMOTION_LABELS,
                                zero_division=0))

    # 5. Confusion matrix
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS,
                ax=ax, cbar_kws={'label': 'Normalised Count'},
                annot_kws={'size': 10})
    ax.set_title(f'Confusion Matrix — Validation Set (6 classes)\nAccuracy: {acc:.1f}%',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted Emotion', fontweight='bold')
    ax.set_ylabel('True Emotion', fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    out = 'evaluation/results/Figure8_Confusion_Matrix_Validation.png'
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")

    # 6. Print raw counts per row for thesis table
    print("\nPer-class raw counts (rows=true, cols=predicted):")
    print("             " + "".join(f"{lbl:>8}" for lbl in EMOTION_LABELS))
    for i, lbl in enumerate(EMOTION_LABELS):
        print(f"{lbl:>10}   " + "".join(f"{v:>8d}" for v in cm[i]))
    print(f"\nTotal: {cm.sum()} samples")

if __name__ == "__main__":
    main()