#!/usr/bin/env python3
"""
Fixed combined training for RAVDESS + CREMA-D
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
import joblib
from tqdm import tqdm
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

class CombinedDataset(Dataset):
    """Dataset for combined RAVDESS + CREMA-D"""
    def __init__(self, filepaths, emotions, dataset_source, seq_len=100, feature_dim=13):
        """
        filepaths: list of file paths
        emotions: list of emotion labels
        dataset_source: list of dataset names ('ravdess' or 'cremad')
        """
        self.filepaths = filepaths
        self.emotions = emotions
        self.dataset_source = dataset_source
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(emotions)
        
        print(f"Combined Dataset: {len(self.filepaths)} samples")
        print(f"  RAVDESS: {sum(1 for s in dataset_source if s == 'ravdess')}")
        print(f"  CREMA-D: {sum(1 for s in dataset_source if s == 'cremad')}")
    
    def load_audio_safe(self, filepath, dataset):
        """Load audio with dataset-specific handling"""
        try:
            # Different handling for different datasets
            if dataset == 'ravdess':
                # RAVDESS files are usually reliable
                audio, sr = librosa.load(filepath, sr=16000, duration=3.0)
            else:  # CREMA-D
                # Try multiple methods for CREMA-D
                try:
                    audio, sr = librosa.load(filepath, sr=16000, duration=3.0)
                except:
                    # If standard load fails, try with different parameters
                    audio, sr = librosa.load(filepath, sr=16000, mono=True, duration=3.0)
            
            return audio, sr
        except Exception as e:
            print(f"Warning: Could not load {os.path.basename(filepath)}: {e}")
            # Return zeros if loading fails
            return np.zeros(48000), 16000
    
    def extract_features_safe(self, audio, sr):
        """Extract features safely"""
        try:
            # Ensure audio length
            target_len = 48000  # 3 seconds at 16kHz
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]
            
            # Extract basic MFCCs only (more reliable)
            mfccs = librosa.feature.mfcc(
                y=audio, sr=sr, n_mfcc=13,
                n_fft=2048, hop_length=512, n_mels=40
            )
            
            # Transpose and ensure correct dimensions
            features = mfccs.T  # (time, 13)
            
            # Fixed length
            if features.shape[0] < self.seq_len:
                pad_size = self.seq_len - features.shape[0]
                features = np.pad(features, ((0, pad_size), (0, 0)), mode='constant')
            else:
                features = features[:self.seq_len, :]
            
            # Ensure exactly 13 features
            features = features[:, :13]
            
            # Normalize
            features = (features - np.mean(features)) / (np.std(features) + 1e-8)
            
            return features.astype(np.float32)
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            # Return zeros if extraction fails
            return np.zeros((self.seq_len, 13), dtype=np.float32)
    
    def __len__(self):
        return len(self.filepaths)
    
    def __getitem__(self, idx):
        filepath = self.filepaths[idx]
        label = self.labels[idx]
        dataset = self.dataset_source[idx]
        
        audio, sr = self.load_audio_safe(filepath, dataset)
        features = self.extract_features_safe(audio, sr)
        
        # Final dimension check
        if features.shape != (self.seq_len, 13):
            features = np.zeros((self.seq_len, 13), dtype=np.float32)
        
        return torch.tensor(features), torch.tensor(label)

class RobustModel(nn.Module):
    """Robust model for combined datasets"""
    def __init__(self, input_dim=13, hidden_dim=128, num_classes=6, num_layers=2, dropout=0.3):
        super(RobustModel, self).__init__()
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x):
        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim*2)
        
        # Attention
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Classify
        return self.classifier(context)

def load_ravdess_data():
    """Load RAVDESS data"""
    print("Loading RAVDESS...")
    
    audio_dir = "data/raw/RAVDESS/Audio_Speech_Actors_01-24"
    filepaths = []
    emotions = []
    
    emotion_map = {
        1: 'neutral', 2: 'neutral',  # calm -> neutral
        3: 'happy', 4: 'sad', 5: 'angry',
        6: 'fear', 7: 'disgust', 8: 'surprised'
    }
    
    actors = [d for d in os.listdir(audio_dir) if os.path.isdir(os.path.join(audio_dir, d))]
    
    for actor in tqdm(actors, desc="RAVDESS actors"):
        actor_path = os.path.join(audio_dir, actor)
        files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
        
        for filename in files:
            parts = filename.split('-')
            if len(parts) >= 3:
                try:
                    emotion_code = int(parts[2])
                    emotion = emotion_map.get(emotion_code, 'neutral')
                    
                    if emotion in ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']:
                        filepaths.append(os.path.join(actor_path, filename))
                        emotions.append(emotion)
                except:
                    continue
    
    print(f"  Loaded {len(filepaths)} RAVDESS files")
    return filepaths, emotions

def load_cremad_data(use_fixed=True):
    """Load CREMA-D data"""
    print("Loading CREMA-D...")
    
    if use_fixed and os.path.exists("data/raw/CREMA-D/AudioWAV_fixed"):
        audio_dir = "data/raw/CREMA-D/AudioWAV_fixed"
        print("  Using fixed CREMA-D files")
    else:
        audio_dir = "data/raw/CREMA-D/AudioWAV"
        print("  Using original CREMA-D files")
    
    if not os.path.exists(audio_dir):
        print(f"  ✗ Directory not found: {audio_dir}")
        return [], []
    
    filepaths = []
    emotions = []
    
    files = [f for f in os.listdir(audio_dir) if f.endswith('.wav')]
    
    # Test first few files
    test_files = files[:5]
    valid_count = 0
    
    print("  Testing file readability...")
    for filename in test_files:
        filepath = os.path.join(audio_dir, filename)
        try:
            audio, sr = librosa.load(filepath, sr=None, duration=0.1)
            if len(audio) > 100:
                valid_count += 1
        except:
            pass
    
    print(f"  Readable files: {valid_count}/{len(test_files)}")
    
    if valid_count == 0:
        print("  ⚠ No readable CREMA-D files found")
        return [], []
    
    # Load all files
    for filename in tqdm(files, desc="CREMA-D files"):
        filepath = os.path.join(audio_dir, filename)
        
        # Parse emotion from filename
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
                    filepaths.append(filepath)
                    emotions.append(emotion)
    
    print(f"  Loaded {len(filepaths)} CREMA-D files")
    return filepaths, emotions

def combine_datasets(ravdess_files, ravdess_emotions, cremad_files, cremad_emotions, max_per_dataset=None):
    """Combine datasets with optional limits"""
    
    if max_per_dataset:
        if len(ravdess_files) > max_per_dataset:
            ravdess_files = ravdess_files[:max_per_dataset]
            ravdess_emotions = ravdess_emotions[:max_per_dataset]
        
        if len(cremad_files) > max_per_dataset:
            cremad_files = cremad_files[:max_per_dataset]
            cremad_emotions = cremad_emotions[:max_per_dataset]
    
    # Combine
    all_files = ravdess_files + cremad_files
    all_emotions = ravdess_emotions + cremad_emotions
    all_sources = ['ravdess'] * len(ravdess_files) + ['cremad'] * len(cremad_files)
    
    print(f"\n✅ Combined dataset:")
    print(f"  Total samples: {len(all_files)}")
    print(f"  RAVDESS: {len(ravdess_files)}")
    print(f"  CREMA-D: {len(cremad_files)}")
    
    from collections import Counter
    emotion_counts = Counter(all_emotions)
    print("\nEmotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")
    
    return all_files, all_emotions, all_sources

def train_combined():
    """Train on combined dataset"""
    print("="*70)
    print("COMBINED RAVDESS + CREMA-D TRAINING")
    print("="*70)
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('evaluation/results', exist_ok=True)
    os.makedirs('evaluation/plots', exist_ok=True)
    
    # Load data
    print("\n📁 Loading datasets...")
    
    ravdess_files, ravdess_emotions = load_ravdess_data()
    cremad_files, cremad_emotions = load_cremad_data(use_fixed=True)
    
    # Check if we have enough data
    if len(ravdess_files) == 0:
        print("❌ No RAVDESS data found!")
        return
    
    if len(cremad_files) == 0:
        print("⚠ No CREMA-D data found, using RAVDESS only")
        cremad_files, cremad_emotions = [], []
    
    # Combine datasets
    all_files, all_emotions, all_sources = combine_datasets(
        ravdess_files, ravdess_emotions,
        cremad_files, cremad_emotions,
        max_per_dataset=500  # Limit for testing
    )
    
    if len(all_files) < 100:
        print("❌ Not enough data for training!")
        return
    
    # Split data
    print("\n📊 Splitting data...")
    X_train, X_temp, y_train, y_temp, s_train, s_temp = train_test_split(
        all_files, all_emotions, all_sources, test_size=0.3, random_state=42, stratify=all_emotions
    )
    
    X_val, X_test, y_val, y_test, s_val, s_test = train_test_split(
        X_temp, y_temp, s_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # Create dataset
    print("\n🛠️ Creating combined dataset...")
    seq_len = 100
    feature_dim = 13
    
    train_dataset = CombinedDataset(X_train, y_train, s_train, seq_len, feature_dim)
    val_dataset = CombinedDataset(X_val, y_val, s_val, seq_len, feature_dim)
    test_dataset = CombinedDataset(X_test, y_test, s_test, seq_len, feature_dim)
    
    num_classes = len(train_dataset.label_encoder.classes_)
    print(f"  Classes: {train_dataset.label_encoder.classes_}")
    
    # Save label encoder
    joblib.dump(train_dataset.label_encoder, 'models/label_encoder_combined.pkl')
    
    # Create dataloaders
    batch_size = 32
    print(f"\n📦 Creating dataloaders (batch size: {batch_size})...")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Test batch
    print("\n🔍 Testing data pipeline...")
    try:
        features, labels = next(iter(train_loader))
        print(f"  ✓ Batch features shape: {features.shape}")
        print(f"  ✓ Batch labels shape: {labels.shape}")
        input_dim = features.shape[2]
    except Exception as e:
        print(f"  ✗ Error: {e}")
        input_dim = feature_dim
    
    # Create model
    print("\n🧠 Creating robust model...")
    model = RobustModel(
        input_dim=input_dim,
        hidden_dim=128,
        num_classes=num_classes,
        num_layers=2,
        dropout=0.3
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"  Using device: {device}")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training
    n_epochs = 30
    best_val_acc = 0
    patience_counter = 0
    patience = 8
    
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
        
        print(f"\n📈 Epoch {epoch+1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'config': {'input_dim': input_dim, 'num_classes': num_classes}
            }, 'models/best_model_combined.pth')
            
            print(f"  💾 Saved best model (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"  ⏳ No improvement ({patience_counter}/{patience})")
        
        if patience_counter >= patience:
            print(f"\n🛑 Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    print("\n🧪 Loading best model...")
    try:
        checkpoint = torch.load('models/best_model_combined.pth', map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  ✓ Loaded model with val acc: {checkpoint['val_acc']:.2f}%")
    except:
        print("  ⚠ Using last model")
    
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
    
    print(f"\n📊 Final Results:")
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print(f"  Best Val Accuracy: {best_val_acc:.2f}%")
    
    # Save results
    results = {
        'dataset': 'RAVDESS + CREMA-D',
        'ravdess_samples': len(ravdess_files),
        'cremad_samples': len(cremad_files),
        'total_samples': len(all_files),
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'model_parameters': sum(p.numel() for p in model.parameters())
    }
    
    import json
    with open('evaluation/results/combined_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("\n" + "="*70)
    print("🎉 COMBINED TRAINING COMPLETE!")
    print("="*70)
    
    return test_acc

def main():
    """Main function"""
    try:
        print("Starting combined RAVDESS + CREMA-D training...")
        accuracy = train_combined()
        
        print(f"\n✅ FINAL COMBINED ACCURACY: {accuracy:.2f}%")
        
        if accuracy > 70:
            print("\n🎉 EXCELLENT! Both datasets working well!")
        elif accuracy > 60:
            print("\n👍 GOOD! Combined dataset is effective!")
        elif accuracy > 50:
            print("\n👌 DECENT! Room for improvement:")
            print("  1. Fix more CREMA-D files")
            print("  2. Use more data")
            print("  3. Try different features")
        else:
            print("\n📈 Training worked! To improve:")
            print("  1. Ensure CREMA-D files are properly fixed")
            print("  2. Balance the datasets")
            print("  3. Hyperparameter tuning")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()