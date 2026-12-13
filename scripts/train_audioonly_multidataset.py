"""
Audio-only model for TESS + RAVDESS + CREMA-D
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import librosa
from tqdm import tqdm
from sklearn.metrics import accuracy_score

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

class AudioOnlyDataset(Dataset):
    def __init__(self, file_paths, labels):
        self.file_paths = file_paths
        self.labels = labels
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        try:
            audio, _ = librosa.load(self.file_paths[idx], sr=16000, duration=2.0)
            target_len = 16000 * 2
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]
            mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=40)
            mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
            return torch.FloatTensor(mfcc).unsqueeze(0), torch.tensor(self.labels[idx])
        except:
            return torch.zeros(1, 40, 125), torch.tensor(self.labels[idx])

class AudioOnlyCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = self.global_pool(x).view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

def main():
    device = torch.device('cpu')
    project_root = Path.cwd()
    
    # Load data
    splits_dir = project_root / "data" / "splits"
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    test_df = pd.read_csv(splits_dir / "test_split.csv")
    
    # Prepare training data
    train_paths = []
    train_labels = []
    
    # RAVDESS
    for _, row in train_df.iterrows():
        train_paths.append(row['file_path_audio'])
        emotion = row['emotion_id']
        if emotion == 7: emotion = 2
        train_labels.append(emotion)
    
    # CREMA-D
    cremad_dir = project_root / "data" / "raw" / "CREMA-D" / "AudioWAV"
    emotion_map = {'ANG': 4, 'DIS': 6, 'FEA': 5, 'HAP': 2, 'NEU': 0, 'SAD': 3}
    for f in list(cremad_dir.glob("*.wav"))[:1000]:
        parts = f.stem.split('_')
        if len(parts) >= 3 and parts[2] in emotion_map:
            train_paths.append(str(f))
            train_labels.append(emotion_map[parts[2]])
    
    # TESS
    tess_dir = project_root / "data" / "raw" / "TESS"
    tess_map = {'angry': 4, 'disgust': 6, 'fear': 5, 'happy': 2, 'neutral': 0, 'sad': 3}
    for f in tess_dir.rglob("*.wav"):
        for emo, label in tess_map.items():
            if emo in f.stem.lower():
                train_paths.append(str(f))
                train_labels.append(label)
                break
    
    # Create dataset
    dataset = AudioOnlyDataset(train_paths[:1500], train_labels[:1500])
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Train
    model = AudioOnlyCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(10):
        model.train()
        correct, total = 0, 0
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            _, pred = output.max(1)
            total += target.size(0)
            correct += pred.eq(target).sum().item()
        
        train_acc = 100 * correct / total
        
        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for data, target in val_loader:
                output = model(data)
                _, pred = output.max(1)
                val_total += target.size(0)
                val_correct += pred.eq(target).sum().item()
        
        val_acc = 100 * val_correct / val_total
        print(f"Epoch {epoch+1}: Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%")
    
    print("\n✅ Audio-only model trained!")

if __name__ == "__main__":
    main()