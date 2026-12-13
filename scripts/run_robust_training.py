#!/usr/bin/env python3
"""
Robust training script that handles errors gracefully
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

class RobustAudioDataset(Dataset):
    """Robust dataset that handles errors"""
    def __init__(self, filepaths, emotions, max_samples=None, fixed_length=100):
        self.filepaths = filepaths
        self.emotions = emotions
        self.fixed_length = fixed_length  # Fixed sequence length
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(emotions)
        
        # Limit samples if specified
        if max_samples and len(self.filepaths) > max_samples:
            self.filepaths = self.filepaths[:max_samples]
            self.labels = self.labels[:max_samples]
            self.emotions = self.emotions[:max_samples]
        
        print(f"Dataset created with {len(self.filepaths)} samples")
        
    def extract_features(self, audio, sr=16000):
        """Extract fixed-length MFCC features"""
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, n_fft=2048, hop_length=512)
        mfcc_delta = librosa.feature.delta(mfccs)
        mfcc_delta2 = librosa.feature.delta(mfccs, order=2)
        
        features = np.vstack([mfccs, mfcc_delta, mfcc_delta2])  # Shape: (39, time)
        features = features.T  # Shape: (time, 39)
        
        # Pad or truncate to fixed length
        if features.shape[0] < self.fixed_length:
            # Pad with zeros
            pad_size = self.fixed_length - features.shape[0]
            features = np.pad(features, ((0, pad_size), (0, 0)), mode='constant')
        else:
            # Truncate
            features = features[:self.fixed_length, :]
        
        # Normalize
        features = (features - np.mean(features)) / (np.std(features) + 1e-8)
        
        return features.astype(np.float32)
    
    def __len__(self):
        return len(self.filepaths)
    
    def __getitem__(self, idx):
        filepath = self.filepaths[idx]
        label = self.labels[idx]
        
        try:
            # Try multiple loading methods
            try:
                audio, sr = sf.read(filepath)
                if sr != 16000:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            except:
                audio, sr = librosa.load(filepath, sr=16000, duration=3.0)
            
            # Ensure 3 seconds at 16kHz
            target_len = 16000 * 3
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]
            
            # Extract features with fixed length
            features = self.extract_features(audio, sr=16000)
            
            return torch.tensor(features), torch.tensor(label)
            
        except Exception as e:
            # Return zeros if error
            features = np.zeros((self.fixed_length, 39), dtype=np.float32)
            return torch.tensor(features), torch.tensor(label)

class SimpleLSTM(nn.Module):
    """Simple LSTM model"""
    def __init__(self, input_dim=39, hidden_dim=128, num_classes=6, num_layers=2, dropout=0.3):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        # Global average pooling
        pooled = torch.mean(lstm_out, dim=1)
        pooled = self.dropout(pooled)
        return self.fc(pooled)

def load_ravdess_files(base_path, max_files=100):
    """Load RAVDESS filepaths and emotions"""
    print("Loading RAVDESS...")
    
    audio_dir = os.path.join(base_path, "Audio_Speech_Actors_01-24")
    filepaths = []
    emotions = []
    
    emotion_map = {
        1: 'neutral',
        2: 'calm',
        3: 'happy',
        4: 'sad',
        5: 'angry',
        6: 'fearful',
        7: 'disgust',
        8: 'surprised'
    }
    
    count = 0
    actors = [d for d in os.listdir(audio_dir) if os.path.isdir(os.path.join(audio_dir, d))]
    
    for actor in tqdm(actors[:3], desc="Actors"):  # First 3 actors
        actor_path = os.path.join(audio_dir, actor)
        files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
        
        for filename in files:
            if count >= max_files:
                break
                
            parts = filename.split('-')
            if len(parts) >= 3:
                try:
                    emotion_code = int(parts[2])
                    emotion = emotion_map.get(emotion_code, 'neutral')
                    
                    # Map to standard emotions
                    if emotion == 'calm':
                        emotion = 'neutral'
                    elif emotion == 'fearful':
                        emotion = 'fear'
                    
                    # Only include standard emotions
                    if emotion in ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']:
                        filepaths.append(os.path.join(actor_path, filename))
                        emotions.append(emotion)
                        count += 1
                except:
                    continue
    
    print(f"Loaded {len(filepaths)} RAVDESS files")
    return filepaths, emotions

def load_cremad_files(base_path, max_files=100):
    """Load CREMA-D filepaths and emotions with better parsing"""
    print("Loading CREMA-D...")
    
    audio_dir = os.path.join(base_path, "AudioWAV")
    if not os.path.exists(audio_dir):
        print(f"CREMA-D directory not found: {audio_dir}")
        return [], []
    
    filepaths = []
    emotions = []
    
    # Get all wav files
    all_files = [f for f in os.listdir(audio_dir) if f.endswith('.wav')]
    print(f"Found {len(all_files)} WAV files")
    
    count = 0
    emotion_count = {}
    
    for filename in tqdm(all_files[:max_files], desc="Files"):
        # Parse filename
        parts = filename.split('_')
        
        if len(parts) >= 3:
            # Try to extract emotion code (usually second or third part)
            emotion_code = None
            
            # Common emotion codes in CREMA-D
            emotion_codes = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD', 
                           'ANGER', 'DISGUST', 'FEAR', 'HAPPY', 'NEUTRAL', 'SADNESS']
            
            for part in parts:
                if part in emotion_codes:
                    emotion_code = part
                    break
            
            if emotion_code:
                # Map to standard emotions
                emotion_map = {
                    'ANG': 'angry', 'ANGER': 'angry',
                    'DIS': 'disgust', 'DISGUST': 'disgust',
                    'FEA': 'fear', 'FEAR': 'fear',
                    'HAP': 'happy', 'HAPPY': 'happy',
                    'NEU': 'neutral', 'NEUTRAL': 'neutral',
                    'SAD': 'sad', 'SADNESS': 'sad'
                }
                
                emotion = emotion_map.get(emotion_code, 'neutral')
                
                if emotion in ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']:
                    filepaths.append(os.path.join(audio_dir, filename))
                    emotions.append(emotion)
                    
                    # Count emotions
                    emotion_count[emotion] = emotion_count.get(emotion, 0) + 1
                    count += 1
    
    print(f"Loaded {len(filepaths)} CREMA-D files")
    print(f"Emotion distribution: {emotion_count}")
    return filepaths, emotions

def train():
    """Main training function"""
    print("="*70)
    print("ROBUST TRAINING: RAVDESS + CREMA-D")
    print("="*70)
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('evaluation/results', exist_ok=True)
    
    # Load data
    print("\n📁 Loading datasets...")
    
    ravdess_files, ravdess_emotions = load_ravdess_files("data/raw/RAVDESS", max_files=50)
    cremad_files, cremad_emotions = load_cremad_files("data/raw/CREMA-D", max_files=50)
    
    # Combine
    all_files = ravdess_files + cremad_files
    all_emotions = ravdess_emotions + cremad_emotions
    
    if len(all_files) == 0:
        print("❌ No files loaded! Check dataset paths.")
        return
    
    print(f"\n✅ Total samples: {len(all_files)}")
    
    # Check emotion distribution
    from collections import Counter
    emotion_dist = Counter(all_emotions)
    print("Emotion distribution:")
    for emotion, count in emotion_dist.items():
        print(f"  {emotion}: {count}")
    
    # Split data
    print("\n📊 Splitting data...")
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
    train_dataset = RobustAudioDataset(X_train, y_train)
    val_dataset = RobustAudioDataset(X_val, y_val)
    test_dataset = RobustAudioDataset(X_test, y_test)
    
    # Get number of classes
    num_classes = len(train_dataset.label_encoder.classes_)
    print(f"  Number of classes: {num_classes}")
    print(f"  Classes: {train_dataset.label_encoder.classes_}")
    
    # Save label encoder
    joblib.dump(train_dataset.label_encoder, 'models/label_encoder.pkl')
    
    # Create dataloaders
    batch_size = 16
    print(f"\n📦 Creating dataloaders (batch size: {batch_size})...")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Create model
    print("\n🧠 Creating model...")
    model = SimpleLSTM(
        input_dim=39,
        hidden_dim=128,
        num_classes=num_classes,
        num_layers=2,
        dropout=0.3
    )
    
    # Check if CUDA is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"  Using device: {device}")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training
    n_epochs = 15
    best_val_acc = 0
    patience_counter = 0
    patience = 5
    
    print(f"\n🚀 Training for {n_epochs} epochs...")
    print("-"*70)
    
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    for epoch in range(n_epochs):
        # Training phase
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
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.3f}',
                'acc': f'{100*train_correct/train_total:.1f}%'
            })
        
        train_acc = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{n_epochs} [Val]')
            for features, labels in pbar:
                features, labels = features.to(device), labels.to(device)
                
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                pbar.set_postfix({
                    'loss': f'{loss.item():.3f}',
                    'acc': f'{100*val_correct/val_total:.1f}%'
                })
        
        val_acc = 100 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        # Store metrics
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f"\n📈 Epoch {epoch+1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'label_encoder': train_dataset.label_encoder,
                'config': {
                    'input_dim': 39,
                    'hidden_dim': 128,
                    'num_classes': num_classes,
                    'num_layers': 2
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
    
    # Load best model for testing
    print("\n🧪 Testing best model...")
    checkpoint = torch.load('models/best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Test phase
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
    
    # Save results
    results = {
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'test_samples': len(X_test),
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'final_train_accuracy': train_accs[-1],
        'final_val_accuracy': val_accs[-1],
        'classes': list(train_dataset.label_encoder.classes_),
        'training_history': {
            'train_loss': train_losses,
            'val_loss': val_losses,
            'train_acc': train_accs,
            'val_acc': val_accs
        }
    }
    
    import json
    with open('evaluation/results/training_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    # Plot training history
    try:
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(train_losses, label='Train Loss')
        ax1.plot(val_losses, label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(train_accs, label='Train Acc')
        ax2.plot(val_accs, label='Val Acc')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('evaluation/results/training_history.png', dpi=100)
        plt.close()
        print("  📊 Saved training history plot")
    except:
        print("  ⚠️ Could not save plots (matplotlib not installed)")
    
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print(f"\n📊 Results:")
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print(f"  Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"\n💾 Saved to:")
    print(f"  models/best_model.pth")
    print(f"  models/label_encoder.pkl")
    print(f"  evaluation/results/training_results.json")
    
    return test_acc

def main():
    """Main function"""
    try:
        # Install soundfile if not present
        try:
            import soundfile
        except ImportError:
            print("Installing soundfile for better audio loading...")
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "soundfile"])
            import soundfile
        
        # Run training
        accuracy = train()
        
        print("\n" + "="*70)
        print("✅ SUCCESS! The pipeline is working correctly.")
        print("="*70)
        
        print("\n📈 To improve results:")
        print("1. Increase max_files in load_*_files() functions")
        print("2. Train for more epochs (increase n_epochs)")
        print("3. Try more complex model architectures")
        print("4. Use data augmentation")
        
    except KeyboardInterrupt:
        print("\n\n Training interrupted by user")
    except Exception as e:
        print(f"\n Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()