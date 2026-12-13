#!/usr/bin/env python3
"""
FINAL FIXED: RAVDESS + TESS with proper model loading
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import librosa
import joblib
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("FINAL FIXED: RAVDESS EMOTION RECOGNITION")
print("="*80)

class FixedAudioDataset(Dataset):
    """Fixed dataset with proper error handling"""
    def __init__(self, filepaths, emotions, seq_len=100, feature_dim=13):
        self.filepaths = filepaths
        self.emotions = emotions
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(emotions)
        
        print(f"Dataset: {len(self.filepaths)} samples")
    
    def safe_load(self, filepath):
        """Safe audio loading"""
        try:
            audio, sr = librosa.load(filepath, sr=16000, duration=3.0)
            return audio, sr
        except:
            return np.zeros(48000), 16000
    
    def extract_features(self, audio, sr):
        """Extract features"""
        # Ensure length
        target_len = 48000
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]
        
        # MFCCs only
        mfccs = librosa.feature.mfcc(
            y=audio, sr=sr, n_mfcc=13,
            n_fft=2048, hop_length=512, n_mels=40
        )
        
        features = mfccs.T
        
        # Fixed length
        if features.shape[0] < self.seq_len:
            pad_size = self.seq_len - features.shape[0]
            features = np.pad(features, ((0, pad_size), (0, 0)), mode='constant')
        else:
            features = features[:self.seq_len, :]
        
        # Ensure 13 features
        features = features[:, :13]
        
        # Normalize
        features = (features - np.mean(features)) / (np.std(features) + 1e-8)
        
        return features.astype(np.float32)
    
    def __len__(self):
        return len(self.filepaths)
    
    def __getitem__(self, idx):
        filepath = self.filepaths[idx]
        label = self.labels[idx]
        
        audio, sr = self.safe_load(filepath)
        features = self.extract_features(audio, sr)
        
        return torch.tensor(features), torch.tensor(label)

class FixedModel(nn.Module):
    """Fixed model without label encoder saving"""
    def __init__(self, input_dim=13, num_classes=7):
        super().__init__()
        
        self.conv1 = nn.Conv1d(input_dim, 32, 3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv1d(64, 128, 3, padding=1)
        
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(128)
        
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        
        # Calculate size
        seq_len = 100
        for _ in range(3):
            seq_len = seq_len // 2
        flattened_size = 128 * seq_len
        
        self.fc1 = nn.Linear(flattened_size, 128)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = x.transpose(1, 2)
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

def load_ravdess():
    """Load RAVDESS data"""
    print("\n📁 Loading RAVDESS...")
    
    audio_dir = "data/raw/RAVDESS/Audio_Speech_Actors_01-24"
    filepaths = []
    emotions = []
    
    emotion_map = {
        1: 'neutral', 2: 'neutral',  # calm -> neutral
        3: 'happy', 4: 'sad', 5: 'angry',
        6: 'fear', 7: 'disgust', 8: 'surprised'
    }
    
    actors = [d for d in os.listdir(audio_dir) if os.path.isdir(os.path.join(audio_dir, d))]
    
    for actor in tqdm(actors, desc="Actors"):
        actor_path = os.path.join(audio_dir, actor)
        files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
        
        for filename in files:
            parts = filename.split('-')
            if len(parts) >= 3:
                try:
                    emotion_code = int(parts[2])
                    emotion = emotion_map.get(emotion_code, 'neutral')
                    
                    if emotion in ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprised']:
                        filepaths.append(os.path.join(actor_path, filename))
                        emotions.append(emotion)
                except:
                    continue
    
    print(f"  ✓ Loaded {len(filepaths)} files")
    
    from collections import Counter
    counts = Counter(emotions)
    print("\nEmotion distribution:")
    for emotion, count in sorted(counts.items()):
        print(f"  {emotion}: {count}")
    
    return filepaths, emotions

def download_tess():
    """Download TESS dataset instructions"""
    print("\n" + "="*80)
    print("DOWNLOAD TESS DATASET FOR BETTER RESULTS")
    print("="*80)
    
    print("\nTESS (Toronto Emotional Speech Set) has 2800 high-quality files.")
    print("Download steps:")
    print("1. Go to: https://tspace.library.utoronto.ca/handle/1807/24487")
    print("2. Click 'Download'")
    print("3. Download 'TESS Toronto emotional speech set data.zip'")
    print("4. Extract to: data/raw/TESS/")
    print("\nExpected structure:")
    print("data/raw/TESS/")
    print("├── OAF_angry/")
    print("├── OAF_disgust/")
    print("├── OAF_fear/")
    print("├── OAF_happy/")
    print("├── OAF_neutral/")
    print("├── OAF_ps/")  # pleasant surprise
    print("└── OAF_sad/")
    
    return [], []

def train_fixed():
    """Fixed training without loading issues"""
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('evaluation/results', exist_ok=True)
    
    # Load RAVDESS
    filepaths, emotions = load_ravdess()
    
    if len(filepaths) == 0:
        print("❌ No RAVDESS data found!")
        return
    
    # Split data
    print("\n📊 Splitting data...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        filepaths, emotions, test_size=0.3, random_state=42, stratify=emotions
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # Create dataset
    print("\n🛠️ Creating dataset...")
    train_dataset = FixedAudioDataset(X_train, y_train)
    val_dataset = FixedAudioDataset(X_val, y_val)
    test_dataset = FixedAudioDataset(X_test, y_test)
    
    num_classes = len(train_dataset.label_encoder.classes_)
    print(f"  Classes: {num_classes}")
    
    # Save label encoder separately
    joblib.dump(train_dataset.label_encoder, 'models/label_encoder.pkl')
    
    # Create dataloaders
    batch_size = 32
    print(f"\n📦 Creating dataloaders (batch size: {batch_size})...")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    print("\n🧠 Creating model...")
    model = FixedModel(input_dim=13, num_classes=num_classes)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"  Device: {device}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    n_epochs = 25
    best_val_acc = 0
    
    print(f"\n🚀 Training for {n_epochs} epochs...")
    print("-"*80)
    
    for epoch in range(n_epochs):
        # Training
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{n_epochs} [Train]')
        for features, labels in pbar:
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            current_acc = 100 * train_correct / train_total
            pbar.set_postfix({'acc': f'{current_acc:.1f}%', 'loss': f'{loss.item():.3f}'})
        
        train_acc = 100 * train_correct / train_total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                
                outputs = model(features)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        
        # Update LR
        scheduler.step(val_acc)
        
        print(f"\n📈 Epoch {epoch+1}:")
        print(f"  Train Acc: {train_acc:.2f}%")
        print(f"  Val Acc: {val_acc:.2f}%")
        
        # Save best model WITHOUT label encoder
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            # Save only model weights
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'num_classes': num_classes,
                'input_dim': 13
            }, 'models/best_model_weights.pth')
            
            print(f"  💾 Saved model weights (Val Acc: {val_acc:.2f}%)")
    
    # Load best model weights
    print("\n🧪 Loading best model...")
    checkpoint = torch.load('models/best_model_weights.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Test
    print("\n🧪 Testing...")
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Testing")
        for features, labels in pbar:
            features, labels = features.to(device), labels.to(device)
            
            outputs = model(features)
            _, predicted = torch.max(outputs, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
            
            current_acc = 100 * test_correct / test_total
            pbar.set_postfix({'acc': f'{current_acc:.1f}%'})
    
    test_acc = 100 * test_correct / test_total
    
    print(f"\n📊 FINAL RESULTS:")
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print(f"  Best Val Accuracy: {best_val_acc:.2f}%")
    
    # Save results
    import json
    results = {
        'dataset': 'RAVDESS',
        'samples': len(filepaths),
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'model_parameters': sum(p.numel() for p in model.parameters())
    }
    
    with open('evaluation/results/final_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("\n" + "="*80)
    print("🎉 TRAINING COMPLETE!")
    print("="*80)
    
    # Show TESS download instructions
    download_tess()
    
    return test_acc

def main():
    """Main function"""
    try:
        print("Starting fixed training...")
        accuracy = train_fixed()
        
        print(f"\n✅ FINAL ACCURACY: {accuracy:.2f}%")
        
        if accuracy > 70:
            print("\n🎉 EXCELLENT! Your model is working great!")
        elif accuracy > 60:
            print("\n👍 VERY GOOD! Solid performance!")
        elif accuracy > 50:
            print("\n👌 GOOD! Room for improvement with TESS dataset.")
        else:
            print("\n📈 Training worked! Add TESS for better results.")
        
        print("\n📁 Files saved:")
        print("   models/best_model_weights.pth")
        print("   models/label_encoder.pkl")
        print("   evaluation/results/final_results.json")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()