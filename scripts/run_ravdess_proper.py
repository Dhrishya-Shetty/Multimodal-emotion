#!/usr/bin/env python3
"""
Proper RAVDESS-only training with good accuracy
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import librosa
import soundfile as sf
import joblib
from tqdm import tqdm
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

class RAVDESSDataset(Dataset):
    """RAVDESS dataset with proper feature extraction"""
    def __init__(self, filepaths, emotions, seq_len=100, feature_dim=40):
        self.filepaths = filepaths
        self.emotions = emotions
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(emotions)
        
        print(f"Dataset: {len(self.filepaths)} samples")
        print(f"Features: MFCCs (13) + Deltas (13) + Delta-Deltas (13) + RMS (1) = {feature_dim}")
    
    def extract_features(self, audio, sr=16000):
        """Extract robust features"""
        # Ensure 3 seconds at 16kHz
        target_len = 48000
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]
        
        # 1. MFCCs (13)
        mfccs = librosa.feature.mfcc(
            y=audio, sr=sr, n_mfcc=13,
            n_fft=2048, hop_length=512, n_mels=40
        )
        
        # 2. Deltas (13)
        mfcc_delta = librosa.feature.delta(mfccs)
        
        # 3. Delta-deltas (13)
        mfcc_delta2 = librosa.feature.delta(mfccs, order=2)
        
        # 4. RMS energy (1)
        rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)
        
        # Combine all features
        features = np.vstack([mfccs, mfcc_delta, mfcc_delta2, rms])
        
        # Transpose to (time, features)
        features = features.T
        
        # Pad/truncate time dimension
        if features.shape[0] < self.seq_len:
            pad_size = self.seq_len - features.shape[0]
            features = np.pad(features, ((0, pad_size), (0, 0)), mode='constant')
        else:
            features = features[:self.seq_len, :]
        
        # Normalize
        features = (features - np.mean(features)) / (np.std(features) + 1e-8)
        
        return features.astype(np.float32)
    
    def __len__(self):
        return len(self.filepaths)
    
    def __getitem__(self, idx):
        filepath = self.filepaths[idx]
        label = self.labels[idx]
        
        # Load audio
        try:
            audio, sr = sf.read(filepath)
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        except:
            audio, sr = librosa.load(filepath, sr=16000, duration=3.0)
        
        features = self.extract_features(audio, sr)
        
        return torch.tensor(features), torch.tensor(label)

class ImprovedModel(nn.Module):
    """Improved model for better accuracy"""
    def __init__(self, input_dim=40, hidden_dim=128, num_classes=6):
        super(ImprovedModel, self).__init__()
        
        # CNN feature extractor
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        
        # Calculate flattened size
        seq_len = 100
        for _ in range(3):
            seq_len = seq_len // 2
        cnn_output_size = 256 * seq_len
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(256, hidden_dim, batch_first=True, bidirectional=True)
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        # x shape: (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.transpose(1, 2)
        
        # CNN layers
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
        
        # Prepare for LSTM: (batch, features, time) -> (batch, time, features)
        x = x.transpose(1, 2)
        
        # LSTM
        lstm_out, _ = self.lstm(x)
        
        # Use last time step
        lstm_out = lstm_out[:, -1, :]
        
        # Fully connected
        return self.fc(lstm_out)

def load_ravdess_all():
    """Load all RAVDESS files"""
    print("Loading RAVDESS dataset...")
    
    audio_dir = "data/raw/RAVDESS/Audio_Speech_Actors_01-24"
    if not os.path.exists(audio_dir):
        print(f"✗ Directory not found: {audio_dir}")
        return [], []
    
    all_files = []
    all_emotions = []
    
    emotion_map = {
        1: 'neutral', 2: 'neutral',  # calm -> neutral
        3: 'happy', 4: 'sad', 5: 'angry',
        6: 'fear', 7: 'disgust', 8: 'surprised'
    }
    
    actors = [d for d in os.listdir(audio_dir) if os.path.isdir(os.path.join(audio_dir, d))]
    
    for actor in tqdm(actors, desc="Loading actors"):
        actor_path = os.path.join(audio_dir, actor)
        files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
        
        for filename in files:
            parts = filename.split('-')
            if len(parts) >= 3:
                try:
                    emotion_code = int(parts[2])
                    emotion = emotion_map.get(emotion_code, 'neutral')
                    
                    if emotion in ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']:
                        filepath = os.path.join(actor_path, filename)
                        all_files.append(filepath)
                        all_emotions.append(emotion)
                except:
                    continue
    
    print(f"\n✅ Loaded {len(all_files)} RAVDESS samples")
    
    from collections import Counter
    emotion_counts = Counter(all_emotions)
    print("\nEmotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")
    
    return all_files, all_emotions

def train():
    """Main training function"""
    print("="*70)
    print("RAVDESS-ONLY TRAINING WITH IMPROVED MODEL")
    print("="*70)
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('evaluation/results', exist_ok=True)
    os.makedirs('evaluation/plots', exist_ok=True)
    
    # Load data
    print("\n📁 Loading RAVDESS data...")
    all_files, all_emotions = load_ravdess_all()
    
    if len(all_files) == 0:
        print("❌ No data loaded!")
        return
    
    # Split data
    print("\n📊 Splitting data (70-15-15)...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        all_files, all_emotions, test_size=0.3, random_state=42, stratify=all_emotions
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # Create datasets
    print("\n🛠️ Creating datasets...")
    train_dataset = RAVDESSDataset(X_train, y_train)
    val_dataset = RAVDESSDataset(X_val, y_val)
    test_dataset = RAVDESSDataset(X_test, y_test)
    
    num_classes = len(train_dataset.label_encoder.classes_)
    feature_dim = train_dataset.feature_dim
    
    print(f"  Classes: {train_dataset.label_encoder.classes_}")
    print(f"  Feature dimension: {feature_dim}")
    
    # Save label encoder
    joblib.dump(train_dataset.label_encoder, 'models/label_encoder_ravdess.pkl')
    
    # Create dataloaders
    batch_size = 32
    print(f"\n📦 Creating dataloaders (batch size: {batch_size})...")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Test batch
    features, labels = next(iter(train_loader))
    print(f"  Batch shape: {features.shape}")
    
    # Create model
    print("\n🧠 Creating improved model...")
    model = ImprovedModel(
        input_dim=feature_dim,
        hidden_dim=128,
        num_classes=num_classes
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"  Using device: {device}")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training
    n_epochs = 40
    best_val_acc = 0
    
    print(f"\n🚀 Training for {n_epochs} epochs...")
    print("-"*70)
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(n_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{n_epochs} [Train]')
        for batch_idx, (features, labels) in enumerate(pbar):
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if batch_idx % 5 == 0:
                current_acc = 100 * train_correct / train_total
                pbar.set_postfix({
                    'loss': f'{loss.item():.3f}',
                    'acc': f'{current_acc:.1f}%'
                })
        
        train_acc = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        # Update LR
        scheduler.step(avg_val_loss)
        
        # Store history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f"\n📈 Epoch {epoch+1}:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.2f}%")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'config': {
                    'input_dim': feature_dim,
                    'hidden_dim': 128,
                    'num_classes': num_classes
                }
            }, 'models/best_model_ravdess_final.pth')
            
            print(f"  💾 Saved best model (Val Acc: {val_acc:.2f}%)")
    
    # Load best model
    print("\n🧪 Loading best model...")
    checkpoint = torch.load('models/best_model_ravdess_final.pth', map_location=device)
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
    
    # Evaluation
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    print(f"\n📊 Final Results:")
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print(f"  Best Val Accuracy: {best_val_acc:.2f}%")
    
    # Confusion matrix
    print("\n📋 Generating confusion matrix...")
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in test_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    cm = confusion_matrix(all_labels, all_preds)
    class_names = list(train_dataset.label_encoder.classes_)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - RAVDESS')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('evaluation/plots/confusion_matrix_ravdess.png', dpi=100)
    plt.close()
    
    # Training history plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history['train_loss'], label='Train Loss', marker='o')
    ax1.plot(history['val_loss'], label='Val Loss', marker='s')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training History - Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(history['train_acc'], label='Train Acc', marker='o')
    ax2.plot(history['val_acc'], label='Val Acc', marker='s')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training History - Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('evaluation/plots/training_history_ravdess.png', dpi=100)
    plt.close()
    
    # Save results
    results = {
        'dataset': 'RAVDESS-only',
        'total_samples': len(all_files),
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'test_samples': len(X_test),
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'model_parameters': sum(p.numel() for p in model.parameters()),
        'feature_dim': feature_dim,
        'classes': class_names,
        'history': history
    }
    
    import json
    with open('evaluation/results/ravdess_final_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("\n" + "="*70)
    print("🎉 RAVDESS TRAINING COMPLETE!")
    print("="*70)
    
    # Show expected accuracy vs literature
    print(f"\n📊 Performance Analysis:")
    print(f"  Your Accuracy: {test_acc:.2f}%")
    print(f"  Expected Range: 70-85% (literature)")
    
    if test_acc >= 75:
        print(f"  ✅ ABOVE AVERAGE! Excellent results!")
    elif test_acc >= 65:
        print(f"  👍 AVERAGE: Good performance")
    else:
        print(f"  📈 BELOW AVERAGE: Room for improvement")
    
    return test_acc

def main():
    """Main function"""
    try:
        print("Starting RAVDESS-only training with improved model...")
        accuracy = train()
        
        print(f"\n✅ FINAL RAVDESS ACCURACY: {accuracy:.2f}%")
        
        # Next steps
        print("\n" + "="*70)
        print("📈 NEXT STEPS TO ADD CREMA-D:")
        print("="*70)
        print("1. Download fresh CREMA-D from:")
        print("   https://www.kaggle.com/datasets/ejlok1/cremad")
        print("\n2. OR download TESS dataset (easier, recommended):")
        print("   https://tspace.library.utoronto.ca/handle/1807/24487")
        print("\n3. After downloading, run combined training:")
        print("   python scripts/run_combined_training.py")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()