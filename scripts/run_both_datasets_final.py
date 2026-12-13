#!/usr/bin/env python3
"""
Train on BOTH RAVDESS and CREMA-D with robust handling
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

class BothDatasets(Dataset):
    """Handle both RAVDESS and CREMA-D"""
    def __init__(self, filepaths, emotions, fixed_length=100):
        self.filepaths = filepaths
        self.emotions = emotions
        self.fixed_length = fixed_length
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(emotions)
        
        print(f"Dataset: {len(self.filepaths)} samples")
    
    def load_audio(self, filepath):
        """Load audio with multiple fallbacks"""
        # Method 1: Try soundfile
        try:
            audio, sr = sf.read(filepath)
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            return audio, 16000
        except:
            pass
        
        # Method 2: Try librosa with error handling
        try:
            audio, sr = librosa.load(filepath, sr=16000, duration=3.0)
            return audio, sr
        except:
            pass
        
        # Method 3: Try with mono conversion
        try:
            audio, sr = librosa.load(filepath, sr=16000, mono=True, duration=3.0)
            return audio, sr
        except:
            pass
        
        # If all fail, return zeros
        print(f"Warning: Using zeros for {os.path.basename(filepath)}")
        return np.zeros(48000), 16000
    
    def extract_features_safe(self, audio, sr=16000):
        """Extract features safely"""
        try:
            # Ensure length
            target_len = 48000
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]
            
            # Extract MFCCs ONLY (13 features)
            mfccs = librosa.feature.mfcc(
                y=audio, sr=sr, n_mfcc=13,
                n_fft=2048, hop_length=512, n_mels=40
            )
            
            # Get time frames
            time_frames = mfccs.shape[1]
            
            # Pad/truncate time dimension
            if time_frames < self.fixed_length:
                pad_width = ((0, 0), (0, self.fixed_length - time_frames))
                mfccs = np.pad(mfccs, pad_width, mode='constant')
            else:
                mfccs = mfccs[:, :self.fixed_length]
            
            # Transpose
            features = mfccs.T  # (time, 13)
            
            # Normalize
            features = (features - np.mean(features)) / (np.std(features) + 1e-8)
            
            return features.astype(np.float32)
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            # Return zeros if fails
            return np.zeros((self.fixed_length, 13), dtype=np.float32)
    
    def __len__(self):
        return len(self.filepaths)
    
    def __getitem__(self, idx):
        filepath = self.filepaths[idx]
        label = self.labels[idx]
        
        audio, sr = self.load_audio(filepath)
        features = self.extract_features_safe(audio, sr)
        
        # Double-check shape
        if features.shape != (self.fixed_length, 13):
            features = np.zeros((self.fixed_length, 13), dtype=np.float32)
        
        return torch.tensor(features), torch.tensor(label)

class CNNLSTMModel(nn.Module):
    """CNN-LSTM hybrid model"""
    def __init__(self, input_dim=13, num_classes=6):
        super(CNNLSTMModel, self).__init__()
        
        # CNN layers
        self.conv1 = nn.Conv1d(input_dim, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        
        # Calculate CNN output size
        seq_len = 100
        seq_len = seq_len // 2  # After first pool
        seq_len = seq_len // 2  # After second pool
        cnn_output_size = 64 * seq_len
        
        # LSTM layer
        self.lstm = nn.LSTM(64, 128, batch_first=True, bidirectional=True)
        
        # Fully connected
        self.fc = nn.Sequential(
            nn.Linear(128 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        # x shape: (batch, time, features) -> (batch, features, time)
        x = x.transpose(1, 2)
        
        # CNN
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
        
        # Prepare for LSTM: (batch, features, time) -> (batch, time, features)
        x = x.transpose(1, 2)
        
        # LSTM
        lstm_out, _ = self.lstm(x)
        
        # Use last time step
        lstm_out = lstm_out[:, -1, :]
        
        # Fully connected
        return self.fc(lstm_out)

def load_both_datasets():
    """Load both RAVDESS and CREMA-D"""
    all_files = []
    all_emotions = []
    
    print("Loading RAVDESS...")
    
    # Load RAVDESS
    ravdess_dir = "data/raw/RAVDESS/Audio_Speech_Actors_01-24"
    if os.path.exists(ravdess_dir):
        emotion_map = {
            1: 'neutral', 2: 'neutral',
            3: 'happy', 4: 'sad', 5: 'angry',
            6: 'fear', 7: 'disgust', 8: 'surprised'
        }
        
        actors = [d for d in os.listdir(ravdess_dir) if os.path.isdir(os.path.join(ravdess_dir, d))]
        
        for actor in tqdm(actors, desc="RAVDESS actors"):
            actor_path = os.path.join(ravdess_dir, actor)
            files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
            
            for filename in files:
                parts = filename.split('-')
                if len(parts) >= 3:
                    try:
                        emotion_code = int(parts[2])
                        emotion = emotion_map.get(emotion_code, 'neutral')
                        
                        if emotion in ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']:
                            all_files.append(os.path.join(actor_path, filename))
                            all_emotions.append(emotion)
                    except:
                        continue
        
        print(f"  RAVDESS: {len([f for f in all_files if 'RAVDESS' in f])} files")
    
    # Load CREMA-D (only if directory exists and has files)
    cremad_dir = "data/raw/CREMA-D/AudioWAV"
    if os.path.exists(cremad_dir):
        print("\nLoading CREMA-D...")
        
        files = [f for f in os.listdir(cremad_dir) if f.endswith('.wav')]
        cremad_count = 0
        
        for filename in tqdm(files[:500], desc="CREMA-D files"):  # Limit to 500 for testing
            parts = filename.split('_')
            
            if len(parts) >= 3:
                emotion_code = None
                for part in parts:
                    part_upper = part.upper()
                    if part_upper in ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']:
                        emotion_code = part_upper
                        break
                
                if emotion_code:
                    emotion_map = {
                        'ANG': 'angry', 'DIS': 'disgust', 'FEA': 'fear',
                        'HAP': 'happy', 'NEU': 'neutral', 'SAD': 'sad'
                    }
                    
                    emotion = emotion_map.get(emotion_code, 'neutral')
                    
                    if emotion in ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']:
                        filepath = os.path.join(cremad_dir, filename)
                        
                        # Test if file can be loaded
                        try:
                            # Quick test
                            audio, sr = librosa.load(filepath, sr=None, duration=0.1)
                            if len(audio) > 100:
                                all_files.append(filepath)
                                all_emotions.append(emotion)
                                cremad_count += 1
                        except:
                            continue
        
        print(f"  CREMA-D (working): {cremad_count} files")
    
    print(f"\n✅ Total samples: {len(all_files)}")
    
    from collections import Counter
    emotion_counts = Counter(all_emotions)
    print("\nEmotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")
    
    return all_files, all_emotions

def train_both_datasets():
    """Train on both datasets"""
    print("="*70)
    print("BOTH DATASETS TRAINING: RAVDESS + CREMA-D")
    print("="*70)
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('evaluation/results', exist_ok=True)
    os.makedirs('evaluation/plots', exist_ok=True)
    
    # Load data
    print("\n📁 Loading both datasets...")
    all_files, all_emotions = load_both_datasets()
    
    if len(all_files) < 100:
        print("❌ Not enough data!")
        return
    
    # Split data
    print("\n📊 Splitting data...")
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
    fixed_length = 100
    
    train_dataset = BothDatasets(X_train, y_train, fixed_length)
    val_dataset = BothDatasets(X_val, y_val, fixed_length)
    test_dataset = BothDatasets(X_test, y_test, fixed_length)
    
    num_classes = len(train_dataset.label_encoder.classes_)
    print(f"  Classes: {train_dataset.label_encoder.classes_}")
    
    # Save label encoder
    joblib.dump(train_dataset.label_encoder, 'models/label_encoder_both.pkl')
    
    # Create dataloaders
    batch_size = 32
    print(f"\n📦 Creating dataloaders (batch size: {batch_size})...")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Test batch
    features, labels = next(iter(train_loader))
    print(f"  Batch shape: {features.shape}")
    input_dim = features.shape[2]
    print(f"  Feature dimension: {input_dim}")
    
    # Create model
    print("\n🧠 Creating CNN-LSTM model...")
    model = CNNLSTMModel(input_dim=input_dim, num_classes=num_classes)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"  Using device: {device}")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training
    n_epochs = 30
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
        for features, labels in pbar:
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.3f}',
                'acc': f'{100*train_correct/train_total:.1f}%'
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
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'config': {'input_dim': input_dim, 'num_classes': num_classes}
            }, 'models/best_model_both.pth')
            
            print(f"  💾 Saved best model (Val Acc: {val_acc:.2f}%)")
    
    # Load best model
    print("\n🧪 Loading best model...")
    checkpoint = torch.load('models/best_model_both.pth', map_location=device)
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
            
            pbar.set_postfix({'acc': f'{100*test_correct/test_total:.1f}%'})
    
    test_acc = 100 * test_correct / test_total
    
    print(f"\n📊 Final Results:")
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print(f"  Best Val Accuracy: {best_val_acc:.2f}%")
    
    # Save results
    results = {
        'dataset': 'RAVDESS + CREMA-D',
        'total_samples': len(all_files),
        'train_samples': len(X_train),
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'model': 'CNN-LSTM',
        'history': history
    }
    
    import json
    with open('evaluation/results/both_datasets_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    # Determine which dataset was used
    ravdess_count = len([f for f in all_files if 'RAVDESS' in f])
    cremad_count = len([f for f in all_files if 'CREMA-D' in f])
    
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print(f"\n📊 Dataset Composition:")
    print(f"  RAVDESS: {ravdess_count} samples")
    print(f"  CREMA-D: {cremad_count} samples")
    print(f"  Total: {len(all_files)} samples")
    
    return test_acc

def main():
    """Main function"""
    try:
        print("Training on BOTH RAVDESS and CREMA-D...")
        accuracy = train_both_datasets()
        
        print(f"\n✅ FINAL ACCURACY: {accuracy:.2f}%")
        
        # Analysis
        if accuracy > 75:
            print("\n🎉 EXCELLENT! Both datasets are working well!")
        elif accuracy > 65:
            print("\n👍 VERY GOOD! Combined dataset improves performance!")
        elif accuracy > 55:
            print("\n👌 GOOD! The model is learning from both datasets.")
        else:
            print("\n📈 Training completed. To improve:")
            print("  1. Fix CREMA-D files (run repair script)")
            print("  2. Use more CREMA-D samples")
            print("  3. Try different model architecture")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()