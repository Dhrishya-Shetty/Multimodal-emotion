#!/usr/bin/env python3
"""
Improved training with data augmentation and better model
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

class AugmentedAudioDataset(Dataset):
    """Dataset with data augmentation"""
    def __init__(self, filepaths, emotions, max_samples=None, fixed_length=100, augment=False):
        self.filepaths = filepaths
        self.emotions = emotions
        self.fixed_length = fixed_length
        self.augment = augment
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(emotions)
        
        if max_samples and len(self.filepaths) > max_samples:
            self.filepaths = self.filepaths[:max_samples]
            self.labels = self.labels[:max_samples]
            self.emotions = self.emotions[:max_samples]
        
        print(f"Dataset created with {len(self.filepaths)} samples")
        print(f"Augmentation: {'ON' if augment else 'OFF'}")
        
    def load_audio(self, filepath):
        """Load audio file with multiple fallbacks"""
        try:
            audio, sr = sf.read(filepath)
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            return audio, 16000
        except:
            try:
                audio, sr = librosa.load(filepath, sr=16000, duration=3.0)
                return audio, sr
            except:
                return np.zeros(48000), 16000
    
    def apply_augmentation(self, audio):
        """Apply audio augmentation"""
        if not self.augment:
            return audio
        
        augmented = audio.copy()
        
        # Add noise
        if np.random.random() < 0.3:
            noise = np.random.randn(len(audio)) * 0.005
            augmented += noise
        
        # Time shift
        if np.random.random() < 0.3:
            shift = np.random.randint(-1600, 1600)  # ±0.1 second
            if shift > 0:
                augmented = np.pad(augmented, (shift, 0))[:-shift]
            else:
                augmented = np.pad(augmented, (0, -shift))[-shift:]
        
        # Pitch shift
        if np.random.random() < 0.3:
            augmented = librosa.effects.pitch_shift(augmented, sr=16000, n_steps=np.random.uniform(-1, 1))
        
        return augmented
    
    def extract_features(self, audio, sr=16000):
        """Extract MFCC features with fixed length"""
        try:
            # Apply augmentation if enabled
            if self.augment:
                audio = self.apply_augmentation(audio)
            
            # Ensure fixed audio length
            target_len = 48000  # 3 seconds at 16kHz
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]
            
            # Extract MFCC features
            mfccs = librosa.feature.mfcc(
                y=audio, sr=sr, n_mfcc=13,
                n_fft=2048, hop_length=512, n_mels=40
            )
            
            # Add delta and delta-delta features
            mfcc_delta = librosa.feature.delta(mfccs)
            mfcc_delta2 = librosa.feature.delta(mfccs, order=2)
            
            # Combine features
            features = np.vstack([mfccs, mfcc_delta, mfcc_delta2])  # (39, time)
            features = features.T  # (time, 39)
            
            # Pad or truncate to fixed length
            if features.shape[0] < self.fixed_length:
                pad_size = self.fixed_length - features.shape[0]
                features = np.pad(features, ((0, pad_size), (0, 0)), mode='constant')
            else:
                features = features[:self.fixed_length, :]
            
            # Normalize
            features = (features - np.mean(features)) / (np.std(features) + 1e-8)
            
            return features.astype(np.float32)
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return np.zeros((self.fixed_length, 39), dtype=np.float32)
    
    def __len__(self):
        return len(self.filepaths)
    
    def __getitem__(self, idx):
        filepath = self.filepaths[idx]
        label = self.labels[idx]
        
        audio, sr = self.load_audio(filepath)
        features = self.extract_features(audio, sr)
        
        return torch.tensor(features), torch.tensor(label)

class EnhancedLSTM(nn.Module):
    """Enhanced LSTM model with more capacity"""
    def __init__(self, input_dim=39, hidden_dim=256, num_classes=6, num_layers=3, dropout=0.4):
        super(EnhancedLSTM, self).__init__()
        
        self.lstm1 = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True, dropout=dropout)
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # LSTM layer
        lstm_out, _ = self.lstm1(x)  # (batch, seq_len, hidden_dim*2)
        
        # Attention mechanism
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Fully connected layers
        output = self.fc(context)
        
        return output

def load_all_files(base_paths, max_files_per_dataset=200):
    """Load files from both datasets"""
    print("Loading datasets...")
    
    all_files = []
    all_emotions = []
    
    # Load RAVDESS
    ravdess_path = base_paths['ravdess']
    audio_dir = os.path.join(ravdess_path, "Audio_Speech_Actors_01-24")
    
    if os.path.exists(audio_dir):
        actors = [d for d in os.listdir(audio_dir) if os.path.isdir(os.path.join(audio_dir, d))]
        count = 0
        
        emotion_map = {
            1: 'neutral', 2: 'neutral',  # calm -> neutral
            3: 'happy', 4: 'sad', 5: 'angry',
            6: 'fear', 7: 'disgust', 8: 'surprised'
        }
        
        for actor in tqdm(actors, desc="RAVDESS Actors"):
            actor_path = os.path.join(audio_dir, actor)
            files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
            
            for filename in files:
                if count >= max_files_per_dataset:
                    break
                    
                parts = filename.split('-')
                if len(parts) >= 3:
                    try:
                        emotion_code = int(parts[2])
                        emotion = emotion_map.get(emotion_code, 'neutral')
                        
                        if emotion in ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']:
                            all_files.append(os.path.join(actor_path, filename))
                            all_emotions.append(emotion)
                            count += 1
                    except:
                        continue
        
        print(f"  RAVDESS: {count} files")
    
    # Load CREMA-D
    cremad_path = base_paths['cremad']
    audio_dir = os.path.join(cremad_path, "AudioWAV")
    
    if os.path.exists(audio_dir):
        all_wavs = [f for f in os.listdir(audio_dir) if f.endswith('.wav')]
        count = 0
        
        for filename in tqdm(all_wavs[:max_files_per_dataset], desc="CREMA-D Files"):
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
                        all_files.append(os.path.join(audio_dir, filename))
                        all_emotions.append(emotion)
                        count += 1
        
        print(f"  CREMA-D: {count} files")
    
    print(f"\n✅ Total: {len(all_files)} samples")
    
    # Balance classes (optional)
    from collections import Counter
    emotion_counts = Counter(all_emotions)
    print("\nEmotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")
    
    return all_files, all_emotions

def train():
    """Main training function"""
    print("="*70)
    print("IMPROVED TRAINING WITH AUGMENTATION")
    print("="*70)
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('evaluation/results', exist_ok=True)
    os.makedirs('evaluation/plots', exist_ok=True)
    
    # Load more data for better accuracy
    print("\n📁 Loading datasets...")
    base_paths = {
        'ravdess': "data/raw/RAVDESS",
        'cremad': "data/raw/CREMA-D"
    }
    
    all_files, all_emotions = load_all_files(base_paths, max_files_per_dataset=None)
    
    if len(all_files) < 50:
        print(" Not enough data! Need at least 50 samples.")
        return
    
    # Split data
    print("\n Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        all_files, all_emotions, test_size=0.2, random_state=42, stratify=all_emotions
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
    )
    
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # Create datasets
    print("\n🛠️ Creating datasets...")
    fixed_length = 100
    
    train_dataset = AugmentedAudioDataset(X_train, y_train, fixed_length=fixed_length, augment=True)
    val_dataset = AugmentedAudioDataset(X_val, y_val, fixed_length=fixed_length, augment=False)
    test_dataset = AugmentedAudioDataset(X_test, y_test, fixed_length=fixed_length, augment=False)
    
    num_classes = len(train_dataset.label_encoder.classes_)
    print(f"  Classes: {train_dataset.label_encoder.classes_}")
    
    # Save label encoder
    joblib.dump(train_dataset.label_encoder, 'models/label_encoder.pkl')
    
    # Create dataloaders
    batch_size = 32
    print(f"\n📦 Creating dataloaders (batch size: {batch_size})...")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Create model
    print("\n🧠 Creating enhanced model...")
    model = EnhancedLSTM(
        input_dim=39,
        hidden_dim=256,
        num_classes=num_classes,
        num_layers=3,
        dropout=0.4
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"  Using device: {device}")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss function with class weighting
    from collections import Counter
    class_counts = Counter(y_train)
    total_samples = sum(class_counts.values())
    class_weights = [total_samples / (len(class_counts) * count) for count in class_counts.values()]
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-5)
    
    # Training
    n_epochs = 30
    best_val_acc = 0
    patience_counter = 0
    patience = 8
    
    print(f"\n🚀 Training for {n_epochs} epochs...")
    print("-"*70)
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }
    
    for epoch in range(n_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{n_epochs} [Train]', leave=False)
        for features, labels in pbar:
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
        
        # Update learning rate
        scheduler.step()
        
        # Store history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f"\n📈 Epoch {epoch+1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            # Save without LabelEncoder object to avoid PyTorch 2.6 issue
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'config': {
                    'input_dim': 39,
                    'hidden_dim': 256,
                    'num_classes': num_classes,
                    'num_layers': 3
                }
            }, 'models/best_model.pth')
            
            print(f"  💾 Saved best model (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"  ⏳ No improvement ({patience_counter}/{patience})")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\n🛑 Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    print("\n🧪 Loading best model...")
    try:
        checkpoint = torch.load('models/best_model.pth', map_location=device, weights_only=False)
    except:
        checkpoint = torch.load('models/best_model.pth', map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Test
    print("\n🧪 Testing...")
    model.eval()
    test_correct = 0
    test_total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Testing", leave=False)
        for features, labels in pbar:
            features, labels = features.to(device), labels.to(device)
            
            outputs = model(features)
            _, predicted = torch.max(outputs, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'acc': f'{100*test_correct/test_total:.1f}%'})
    
    test_acc = 100 * test_correct / test_total
    
    # Evaluation metrics
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    class_names = list(train_dataset.label_encoder.classes_)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    print(f"\n📊 Final Results:")
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print(f"  Best Val Accuracy: {best_val_acc:.2f}%")
    print(f"  Weighted F1-Score: {f1:.4f}")
    
    # Classification report
    print("\n📋 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('evaluation/plots/confusion_matrix.png', dpi=100)
    plt.close()
    
    # Plot training history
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
    plt.savefig('evaluation/plots/training_history.png', dpi=100)
    plt.close()
    
    # Save results
    results = {
        'dataset_size': len(all_files),
        'train_size': len(X_train),
        'val_size': len(X_val),
        'test_size': len(X_test),
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'weighted_f1': f1,
        'classes': class_names,
        'class_distribution': dict(Counter(all_emotions)),
        'training_history': history
    }
    
    import json
    with open('evaluation/results/final_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print(f"\n💾 Results saved:")
    print(f"  models/best_model.pth")
    print(f"  evaluation/results/final_results.json")
    print(f"  evaluation/plots/confusion_matrix.png")
    print(f"  evaluation/plots/training_history.png")
    
    return test_acc

def main():
    """Main function"""
    try:
        # Check and install required packages
        required = ['soundfile', 'seaborn', 'tqdm']
        for package in required:
            try:
                __import__(package)
            except ImportError:
                print(f"Installing {package}...")
                import subprocess
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        
        print("Starting improved training with augmentation...")
        accuracy = train()
        
        print("\n" + "="*70)
        print(f"✅ Final Test Accuracy: {accuracy:.2f}%")
        print("="*70)
        
        print("\n📈 To further improve:")
        print("1. Use all data (remove max_files_per_dataset limit)")
        print("2. Increase model capacity")
        print("3. Add more augmentation techniques")
        print("4. Use pretrained audio models (Wav2Vec2, etc.)")
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Training interrupted")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()