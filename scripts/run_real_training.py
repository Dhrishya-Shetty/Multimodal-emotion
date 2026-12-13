#!/usr/bin/env python3
"""
Real training script for RAVDESS + CREMA-D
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

class AudioEmotionDataset(Dataset):
    """Dataset for audio emotion recognition"""
    def __init__(self, filepaths, emotions, target_frames=94):
        self.filepaths = filepaths
        self.emotions = emotions
        self.target_frames = target_frames
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(emotions)
        
    def extract_features(self, audio_path):
        """Extract MFCC features from audio file with fixed length"""
        try:
            # Load audio with fixed duration
            audio, sr = librosa.load(audio_path, sr=16000, duration=3.0)
            
            # Extract MFCC features with fixed parameters
            mfccs = librosa.feature.mfcc(
                y=audio, 
                sr=sr, 
                n_mfcc=13,
                n_fft=2048,
                hop_length=512,
                n_mels=128
            )
            
            # Ensure fixed number of time frames
            if mfccs.shape[1] < self.target_frames:
                # Pad along time axis
                pad_width = self.target_frames - mfccs.shape[1]
                mfccs = np.pad(mfccs, ((0, 0), (0, pad_width)), mode='constant')
            else:
                mfccs = mfccs[:, :self.target_frames]
            
            # Extract delta features
            mfcc_delta = librosa.feature.delta(mfccs)
            mfcc_delta2 = librosa.feature.delta(mfccs, order=2)
            
            # Combine features
            features = np.vstack([mfccs, mfcc_delta, mfcc_delta2])
            return features.T.astype(np.float32)  # (time_frames, 39)
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            # Return zeros with consistent shape
            return np.zeros((self.target_frames, 39), dtype=np.float32)
    
    def __len__(self):
        return len(self.filepaths)
    
    def __getitem__(self, idx):
        features = self.extract_features(self.filepaths[idx])
        label = self.labels[idx]
        return torch.tensor(features), torch.tensor(label)

class EmotionLSTM(nn.Module):
    """LSTM model for emotion recognition"""
    def __init__(self, input_dim, hidden_dim, num_classes, num_layers=2, dropout=0.3):
        super(EmotionLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers, 
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        # Use mean of all time steps
        mean_out = torch.mean(lstm_out, dim=1)
        mean_out = self.dropout(mean_out)
        return self.fc(mean_out)

def load_ravdess_data(base_path, max_files=200):
    """Load RAVDESS dataset"""
    print("Loading RAVDESS data...")
    
    audio_path = os.path.join(base_path, "Audio_Speech_Actors_01-24")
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
    actor_folders = [d for d in os.listdir(audio_path) if os.path.isdir(os.path.join(audio_path, d))]
    
    for actor_folder in tqdm(actor_folders[:6]):  # First 6 actors for speed
        actor_path = os.path.join(audio_path, actor_folder)
        for filename in os.listdir(actor_path):
            if filename.endswith('.wav') and count < max_files:
                # Parse filename
                parts = filename.split('-')
                if len(parts) >= 3:
                    try:
                        emotion_code = int(parts[2])
                        emotion = emotion_map.get(emotion_code, 'neutral')
                        
                        # Map to common emotions
                        if emotion == 'calm':
                            emotion = 'neutral'
                        elif emotion == 'fearful':
                            emotion = 'fear'
                        elif emotion == 'surprised':
                            continue  # Skip surprised as CREMA-D doesn't have it
                        
                        # Only include common emotions
                        if emotion in ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']:
                            filepaths.append(os.path.join(actor_path, filename))
                            emotions.append(emotion)
                            count += 1
                    except:
                        continue
    
    print(f"Loaded {len(filepaths)} RAVDESS samples")
    return filepaths, emotions

def load_cremad_data(base_path, max_files=200):
    """Load CREMA-D dataset"""
    print("Loading CREMA-D data...")
    
    audio_path = os.path.join(base_path, "AudioWAV")
    filepaths = []
    emotions = []
    
    emotion_map = {
        'ANG': 'angry',
        'DIS': 'disgust',
        'FEA': 'fear',
        'HAP': 'happy',
        'NEU': 'neutral',
        'SAD': 'sad'
    }
    
    count = 0
    wav_files = [f for f in os.listdir(audio_path) if f.endswith('.wav')]
    
    for filename in tqdm(wav_files[:max_files]):
        parts = filename.split('_')
        if len(parts) >= 4:
            try:
                emotion_code = parts[2]
                emotion = emotion_map.get(emotion_code, 'neutral')
                
                if emotion in ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']:
                    filepaths.append(os.path.join(audio_path, filename))
                    emotions.append(emotion)
                    count += 1
            except:
                continue
    
    print(f"Loaded {len(filepaths)} CREMA-D samples")
    return filepaths, emotions

def calculate_class_weights(emotions):
    """Calculate class weights for imbalanced data"""
    from sklearn.utils.class_weight import compute_class_weight
    
    unique_classes = np.unique(emotions)
    class_weights = compute_class_weight(
        'balanced', 
        classes=unique_classes, 
        y=emotions
    )
    
    # Convert to tensor
    weight_dict = {cls: weight for cls, weight in zip(unique_classes, class_weights)}
    print("Class weights:", weight_dict)
    
    return class_weights

def train_model():
    """Main training function"""
    print("="*60)
    print("Starting Real Training")
    print("="*60)
    
    # Load data
    ravdess_files, ravdess_emotions = load_ravdess_data("data/raw/RAVDESS", max_files=100)
    cremad_files, cremad_emotions = load_cremad_data("data/raw/CREMA-D", max_files=100)
    
    # Combine datasets
    all_files = ravdess_files + cremad_files
    all_emotions = ravdess_emotions + cremad_emotions
    
    print(f"\nTotal samples: {len(all_files)}")
    print(f"Emotion distribution:")
    emotion_counts = {}
    for emotion in all_emotions:
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
    
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")
    
    # Calculate class weights
    class_weights = calculate_class_weights(all_emotions)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        all_files, all_emotions, test_size=0.2, random_state=42, stratify=all_emotions
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
    )
    
    print(f"\nData splits:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = AudioEmotionDataset(X_train, y_train, target_frames=94)
    val_dataset = AudioEmotionDataset(X_val, y_val, target_frames=94)
    test_dataset = AudioEmotionDataset(X_test, y_test, target_frames=94)
    
    # Get number of classes
    num_classes = len(train_dataset.label_encoder.classes_)
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {train_dataset.label_encoder.classes_}")
    
    # Save label encoder
    os.makedirs('models', exist_ok=True)
    joblib.dump(train_dataset.label_encoder, 'models/label_encoder.pkl')
    
    # Create dataloaders
    batch_size = 16
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Create model
    input_dim = 39  # MFCC + delta + delta-delta
    hidden_dim = 128
    model = EmotionLSTM(input_dim, hidden_dim, num_classes)
    
    # Loss with class weights
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training loop
    n_epochs = 30
    best_val_acc = 0
    patience_counter = 0
    patience = 10
    
    print(f"\nTraining for {n_epochs} epochs...")
    
    for epoch in range(n_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{n_epochs}')
        for batch_idx, (features, labels) in enumerate(pbar):
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            # Update progress bar
            if batch_idx % 5 == 0:
                pbar.set_postfix({
                    'loss': loss.item(),
                    'acc': 100 * train_correct / train_total if train_total > 0 else 0
                })
        
        train_acc = 100 * train_correct / train_total if train_total > 0 else 0
        avg_train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else 0
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for features, labels in val_loader:
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total if val_total > 0 else 0
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1}: "
              f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
              f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': {'input_dim': input_dim, 'hidden_dim': hidden_dim, 'num_classes': num_classes}
            }, 'models/best_model.pth')
            print(f"  ✓ Saved best model with val accuracy: {val_acc:.2f}%")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Load best model for testing
    if os.path.exists('models/best_model.pth'):
        checkpoint = torch.load('models/best_model.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Test
    model.eval()
    test_correct = 0
    test_total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in test_loader:
            outputs = model(features)
            _, predicted = torch.max(outputs, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.numpy())
            all_labels.extend(labels.numpy())
    
    test_acc = 100 * test_correct / test_total if test_total > 0 else 0
    print(f"\nTest Accuracy: {test_acc:.2f}%")
    
    # Calculate per-class accuracy
    from sklearn.metrics import confusion_matrix, classification_report
    
    print("\nClassification Report:")
    print(classification_report(
        all_labels, 
        all_preds, 
        target_names=train_dataset.label_encoder.classes_
    ))
    
    # Save results
    os.makedirs('evaluation/results', exist_ok=True)
    results = {
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'test_samples': len(X_test),
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'classes': list(train_dataset.label_encoder.classes_),
        'class_distribution': emotion_counts,
        'class_weights': class_weights.tolist()
    }
    
    import json
    with open('evaluation/results/training_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    # Save confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    np.save('evaluation/results/confusion_matrix.npy', cm)
    
    print(f"\nResults saved to evaluation/results/training_results.json")
    print(f"Model saved to models/best_model.pth")
    print(f"Label encoder saved to models/label_encoder.pkl")
    
    return test_acc

def main():
    """Main function"""
    print("Starting RAVDESS + CREMA-D training pipeline...")
    
    try:
        # Check if datasets exist
        if not os.path.exists("data/raw/RAVDESS"):
            print("Error: RAVDESS dataset not found!")
            return
        
        if not os.path.exists("data/raw/CREMA-D"):
            print("Error: CREMA-D dataset not found!")
            return
        
        # Install required packages if missing
        try:
            import librosa
        except ImportError:
            print("Installing librosa...")
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "librosa", "soundfile"])
            import librosa
        
        # Run training
        accuracy = train_model()
        
        print("\n" + "="*60)
        print(f"🎉 Training completed! Test Accuracy: {accuracy:.2f}%")
        print("="*60)
        
        print("\nNext steps to improve:")
        print("1. Increase max_files parameter to use more data")
        print("2. Train for more epochs")
        print("3. Try different model architectures (CNN, Transformer)")
        print("4. Add data augmentation")
        print("5. Use more advanced features (Mel-spectrograms)")
        
    except Exception as e:
        print(f"\n✗ Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()