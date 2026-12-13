"""
check_checkpoint.py
Loads best_model_6class.pth into EmotionCNN (audio-only 6-class CNN)
and evaluates it on the same 568-clip validation set.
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
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

EMOTION_MAP = {
    'neutral': 0, 'happy': 1, 'sad': 2,
    'angry': 3, 'fear': 4, 'fearful': 4, 'disgust': 5,
    'calm': None, 'surprised': None, 'pleasant_surprise': None,
}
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
            mfcc = np.pad(mfcc, ((0, 0), (0, 125 - mfcc.shape[1])))
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        return torch.FloatTensor(mfcc).unsqueeze(0)
    except Exception:
        return torch.zeros(1, 40, 125)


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


class SampleDataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        return extract_features(path), label


def build_val_samples(project_root):
    splits_dir = project_root / "data" / "splits"
    tess_dir   = project_root / "data" / "raw" / "TESS"
    val_samples = []

    val_df = pd.read_csv(splits_dir / "val_split.csv")
    for _, r in val_df.iterrows():
        lbl = EMOTION_MAP.get(r['emotion_label'])
        if lbl is not None:
            val_samples.append((r['file_path_audio'], lbl))

    tess_map = {'angry': 3, 'disgust': 5, 'fear': 4,
                'happy': 1, 'neutral': 0, 'sad': 2}
    tess_files, tess_labels = [], []
    for f in tess_dir.rglob("*.wav"):
        for emo, lbl in tess_map.items():
            if emo in f.stem.lower():
                tess_files.append(str(f))
                tess_labels.append(lbl)
                break

    _, tf, _, tl = train_test_split(
        tess_files, tess_labels, test_size=0.20,
        stratify=tess_labels, random_state=42
    )
    for f, l in zip(tf, tl):
        val_samples.append((f, l))
    return val_samples


def main():
    project_root = Path.cwd()
    device = torch.device('cpu')

    ckpt = torch.load("best_model_6class.pth", map_location=device)
    print("Checkpoint keys:", list(ckpt.keys()))
    print("Recorded val_acc:", ckpt.get("val_acc", "not stored"))

    # Parameter count of the checkpoint
    sd = ckpt["model_state_dict"]
    total = sum(v.numel() for v in sd.values())
    print(f"Total params in checkpoint: {total:,}")

    # Confirm every key fits EmotionCNN
    model = EmotionCNN(NUM_CLASSES).to(device)
    try:
        model.load_state_dict(sd)
        print("Checkpoint matches EmotionCNN architecture: YES")
    except Exception as e:
        print("Checkpoint does NOT match EmotionCNN:", str(e)[:200])
        return
    model.eval()

    # Evaluate on 568 validation clips
    val_samples = build_val_samples(project_root)
    print(f"Validation samples: {len(val_samples)}")

    loader = DataLoader(SampleDataset(val_samples), batch_size=16,
                        shuffle=False, num_workers=0)
    preds, labels = [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Evaluating"):
            x = x.to(device)
            _, p = model(x).max(1)
            preds.extend(p.cpu().numpy())
            labels.extend(y)

    correct = int(np.sum(np.array(preds) == np.array(labels)))
    acc = 100 * accuracy_score(labels, preds)
    print(f"\nCorrect: {correct}/{len(labels)}")
    print(f"Accuracy: {acc:.2f}%")

    if correct == 523 and abs(acc - 92.08) < 0.2:
        print("\n>>> MATCH: 92.08% reproduced from this checkpoint <<<")
        print(">>> The model behind all reported results is the audio-only CNN. <<<")
    else:
        print("\n>>> MISMATCH: this checkpoint does not reproduce 92.08%. <<<")


if __name__ == "__main__":
    main()