#!/usr/bin/env python3
"""
RAVDESS + TESS Combined Training with Complete Evaluation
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

class TESSRAVDESSDataset(Dataset):
    """Combined TESS + RAVDESS dataset"""
    def __init__(self, filepaths, emotions, seq_len=100, feature_dim=13, augment=False):
        self.filepaths = filepaths
        self.emotions = emotions
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.augment = augment
        
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(emotions)
        
        print(f"Dataset: {len(self.filepaths)} samples")
    
    def load_and_extract(self, filepath):
        """Load audio and extract features"""
        try:
            # Load audio
            audio, sr = librosa.load(filepath, sr=16000, duration=3.0)
            
            # Ensure length
            target_len = 48000
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]
            
            # Simple augmentation
            if self.augment and np.random.random() < 0.5:
                # Add noise
                noise = np.random.randn(len(audio)) * 0.01
                audio = audio + noise
            
            # Extract MFCC features
            mfccs = librosa.feature.mfcc(
                y=audio, sr=sr, n_mfcc=13,
                n_fft=2048, hop_length=512, n_mels=40
            )
            
            # Standardize shape
            features = mfccs.T  # (time, 13)
            
            # Fixed length
            if features.shape[0] < self.seq_len:
                pad_size = self.seq_len - features.shape[0]
                features = np.pad(features, ((0, pad_size), (0, 0)), mode='constant')
            else:
                features = features[:self.seq_len, :]
            
            # Normalize
            features = (features - np.mean(features)) / (np.std(features) + 1e-8)
            
            return features.astype(np.float32)
            
        except Exception as e:
            # Return zeros if error
            print(f"Warning for {os.path.basename(filepath)}: {e}")
            return np.zeros((self.seq_len, 13), dtype=np.float32)
    
    def __len__(self):
        return len(self.filepaths)
    
    def __getitem__(self, idx):
        features = self.load_and_extract(self.filepaths[idx])
        label = self.labels[idx]
        return torch.tensor(features, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

class EmotionNet(nn.Module):
    """Neural network for emotion recognition"""
    def __init__(self, input_dim=13, num_classes=7, dropout=0.3):
        super(EmotionNet, self).__init__()
        
        # CNN layers
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
        # Calculate flattened size
        seq_len = 100
        for _ in range(3):
            seq_len = seq_len // 2
        flattened_size = 256 * seq_len
        
        # Fully connected
        self.fc1 = nn.Linear(flattened_size, 128)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        # (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.transpose(1, 2)
        
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # Flatten and classify
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

def load_ravdess_data():
    """Load RAVDESS data"""
    print("Loading RAVDESS...")
    
    audio_dir = "data/raw/RAVDESS/Audio_Speech_Actors_01-24"
    filepaths = []
    emotions = []
    
    # RAVDESS emotion mapping
    emotion_map = {
        1: 'neutral',
        2: 'neutral',  # calm -> neutral
        3: 'happy',
        4: 'sad',
        5: 'angry',
        6: 'fear',
        7: 'disgust',
        8: 'surprise'  # Keep surprise for TESS compatibility
    }
    
    actors = [d for d in os.listdir(audio_dir) if os.path.isdir(os.path.join(audio_dir, d))]
    
    for actor in tqdm(actors, desc="RAVDESS"):
        actor_path = os.path.join(audio_dir, actor)
        files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
        
        for filename in files:
            parts = filename.split('-')
            if len(parts) >= 3:
                try:
                    emotion_code = int(parts[2])
                    emotion = emotion_map.get(emotion_code, 'neutral')
                    
                    # Include all emotions
                    filepaths.append(os.path.join(actor_path, filename))
                    emotions.append(emotion)
                except:
                    continue
    
    print(f"  ✓ RAVDESS: {len(filepaths)} files")
    return filepaths, emotions

def load_tess_data():
    """Load TESS data - files are in root folder with emotion in filename"""
    print("Loading TESS...")
    
    base_path = "data/raw/TESS"
    filepaths = []
    emotions = []
    
    if not os.path.exists(base_path):
        print("  ⚠ TESS directory not found")
        return filepaths, emotions
    
    print(f"  Searching in: {base_path}")
    
    # Get all WAV files
    import glob
    wav_files = glob.glob(os.path.join(base_path, "*.wav"))
    
    if not wav_files:
        print("  ⚠ No WAV files found in TESS folder")
        return filepaths, emotions
    
    print(f"  Found {len(wav_files)} WAV files")
    
    # Map TESS filename patterns to emotions
    emotion_mapping = {
        'angry': ['angry', 'anger'],
        'disgust': ['disgust'],
        'fear': ['fear', 'fearful'],
        'happy': ['happy', 'happiness'],
        'neutral': ['neutral'],
        'sad': ['sad', 'sadness'],
        'surprise': ['surprise', 'ps']  # 'ps' means pleasant surprise in TESS
    }
    
    # Process each file
    for wav_file in wav_files:
        filename = os.path.basename(wav_file).lower()
        
        # Determine emotion from filename
        emotion = None
        
        # Try direct emotion matching
        for target_emotion, keywords in emotion_mapping.items():
            for keyword in keywords:
                if keyword in filename:
                    emotion = target_emotion
                    break
            if emotion:
                break
        
        # Special case for "ps" (pleasant surprise)
        if not emotion and 'ps' in filename:
            emotion = 'surprise'
        
        # Special case for youth/young variations
        if not emotion and 'youth' in filename:
            # Extract emotion from pattern like "YAF_youth_angry.wav"
            for target_emotion, keywords in emotion_mapping.items():
                for keyword in keywords:
                    if keyword in filename:
                        emotion = target_emotion
                        break
                if emotion:
                    break
        
        if emotion:
            filepaths.append(wav_file)
            emotions.append(emotion)
        else:
            print(f"    ⚠ Could not determine emotion for: {filename}")
    
    # Show counts
    from collections import Counter
    emotion_counts = Counter(emotions)
    
    print(f"\n  TESS emotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"    {emotion}: {count}")
    
    print(f"\n  ✓ Loaded {len(filepaths)} TESS files")
    
    return filepaths, emotions

def create_combined_dataset():
    """Create combined RAVDESS + TESS dataset"""
    
    print("\n" + "="*60)
    print("CREATING RAVDESS + TESS DATASET")
    print("="*60)
    
    # Load both datasets
    ravdess_files, ravdess_emotions = load_ravdess_data()
    tess_files, tess_emotions = load_tess_data()
    
    print(f"\nDataset sizes:")
    print(f"  RAVDESS: {len(ravdess_files)} files")
    print(f"  TESS: {len(tess_files)} files")
    
    if len(tess_files) == 0:
        print("\n⚠ TESS not found, using RAVDESS only")
        tess_files, tess_emotions = [], []
    
    # Combine
    all_files = ravdess_files + tess_files
    all_emotions = ravdess_emotions + tess_emotions
    
    print(f"  Combined: {len(all_files)} total files")
    
    # Show emotion distribution
    from collections import Counter
    emotion_counts = Counter(all_emotions)
    print("\nEmotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")
    
    return all_files, all_emotions

def train_tess_combined():
    """Train on combined dataset"""
    print("="*70)
    print("RAVDESS + TESS EMOTION RECOGNITION")
    print("="*70)
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('evaluation/results', exist_ok=True)
    os.makedirs('evaluation/plots', exist_ok=True)
    
    # Create dataset
    print("\n📁 Loading datasets...")
    all_files, all_emotions = create_combined_dataset()
    
    if len(all_files) < 100:
        print("❌ Not enough data!")
        return None, None, None, None
    
    # Split data (70-15-15)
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
    seq_len = 100
    feature_dim = 13
    
    train_dataset = TESSRAVDESSDataset(X_train, y_train, seq_len, feature_dim, augment=True)
    val_dataset = TESSRAVDESSDataset(X_val, y_val, seq_len, feature_dim, augment=False)
    test_dataset = TESSRAVDESSDataset(X_test, y_test, seq_len, feature_dim, augment=False)
    
    num_classes = len(train_dataset.label_encoder.classes_)
    print(f"  Classes: {train_dataset.label_encoder.classes_}")
    print(f"  Number of classes: {num_classes}")
    
    # Save label encoder
    joblib.dump(train_dataset.label_encoder, 'models/label_encoder_tess.pkl')
    
    # Create dataloaders
    batch_size = 32
    print(f"\n📦 Creating dataloaders (batch size: {batch_size})...")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Test batch
    features, labels = next(iter(train_loader))
    print(f"  ✓ Batch shape: {features.shape}")
    
    # Create model
    print("\n🧠 Creating EmotionNet model...")
    model = EmotionNet(
        input_dim=feature_dim,
        num_classes=num_classes,
        dropout=0.3
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"  Device: {device}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training
    n_epochs = 30
    best_val_acc = 0
    
    print(f"\n🚀 Training for {n_epochs} epochs...")
    print("-"*70)
    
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
                'train_acc': train_acc,
                'label_encoder': train_dataset.label_encoder,
                'config': {
                    'input_dim': feature_dim,
                    'num_classes': num_classes,
                    'model': 'EmotionNet'
                }
            }, 'models/best_model_tess.pth')
            
            print(f"  💾 Saved best model (Val Acc: {val_acc:.2f}%)")
    
    # ============ AFTER TRAINING - LOAD BEST MODEL ============
    print("\n🧪 Loading best model...")
    # For older PyTorch versions - don't use weights_only
    checkpoint = torch.load('models/best_model_tess.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    # ============ TESTING ============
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
    
    # ============ COMPREHENSIVE EVALUATION & CONFUSION MATRIX ============
    print("\n" + "="*70)
    print("📊 GENERATING CONFUSION MATRIX & METRICS")
    print("="*70)
    
    from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score, precision_recall_fscore_support
    import matplotlib.pyplot as plt
    import seaborn as sns
    import json
    
    # Collect all predictions and true labels
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    
    # Convert to numpy arrays
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    
    # Get class names
    class_names = test_dataset.label_encoder.classes_
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
        # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, average=None
    )
    # Print confusion matrix as text
    print("\n📋 CONFUSION MATRIX (Counts):")
    print("="*70)
    print(f"{'':<12}", end="")
    for name in class_names:
        print(f"{name:<10}", end="")
    print("\n" + "-"*70)
    
    for i, true_name in enumerate(class_names):
        print(f"{true_name:<12}", end="")
        for j in range(len(class_names)):
            print(f"{cm[i, j]:<10}", end="")
        print()
    
    # Print normalized confusion matrix
    print("\n📋 CONFUSION MATRIX (Normalized):")
    print("="*70)
    print(f"{'':<12}", end="")
    for name in class_names:
        print(f"{name:<10}", end="")
    print("\n" + "-"*70)
    
    for i, true_name in enumerate(class_names):
        print(f"{true_name:<12}", end="")
        for j in range(len(class_names)):
            print(f"{cm_normalized[i, j]:.3f}    ", end="")
        print()
    
    # Print overall metrics
    print(f"\n📊 OVERALL METRICS:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    
    # Print classification report
    print("\n📋 CLASSIFICATION REPORT:")
    print("="*70)
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # ============ PLOT CONFUSION MATRIX ============
    
    # 1. Confusion Matrix - Counts
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Audio-Only Emotion Recognition - Confusion Matrix (Counts)', fontsize=14, pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('evaluation/plots/confusion_matrix_counts.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Confusion Matrix - Normalized
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='RdYlGn',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Audio-Only Emotion Recognition - Confusion Matrix (Normalized)', fontsize=14, pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('evaluation/plots/confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Confusion Matrix - Detailed (Counts + Percentages)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_normalized, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    
    plt.colorbar(im, ax=ax, label='Normalized Value')
    
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text = ax.text(j, i, f'{cm[i, j]}\n({cm_normalized[i, j]:.1%})',
                          ha="center", va="center", 
                          color="white" if cm_normalized[i, j] > 0.5 else "black",
                          fontsize=9)
    
    ax.set_title('Audio-Only Emotion Recognition\nConfusion Matrix with Counts and Percentages', 
                fontsize=14, pad=20)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('evaluation/plots/confusion_matrix_detailed.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Per-class metrics bar chart
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(class_names))
    width = 0.25
    
    ax.bar(x - width, precision_per_class, width, label='Precision', color='skyblue')
    ax.bar(x, recall_per_class, width, label='Recall', color='lightgreen')
    ax.bar(x + width, f1_per_class, width, label='F1-Score', color='salmon')
    
    ax.set_xlabel('Emotion Class', fontsize=14)
    ax.set_ylabel('Score', fontsize=14)
    ax.set_title('Per-Class Precision, Recall, and F1-Score', fontsize=16, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    # Add value labels
    for i in range(len(class_names)):
        ax.text(i - width, precision_per_class[i] + 0.02, f'{precision_per_class[i]:.2f}', 
                ha='center', va='bottom', fontsize=9)
        ax.text(i, recall_per_class[i] + 0.02, f'{recall_per_class[i]:.2f}', 
                ha='center', va='bottom', fontsize=9)
        ax.text(i + width, f1_per_class[i] + 0.02, f'{f1_per_class[i]:.2f}', 
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('evaluation/plots/per_class_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Overall metrics bar chart
    plt.figure(figsize=(8, 6))
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metrics_values = [accuracy, precision, recall, f1]
    colors = ['skyblue', 'lightgreen', 'salmon', 'gold']
    
    bars = plt.bar(metrics_names, metrics_values, color=colors)
    plt.title('Overall Model Performance Metrics', fontsize=16, pad=20)
    plt.ylabel('Score', fontsize=14)
    plt.ylim([0, 1.05])
    
    for bar, value in zip(bars, metrics_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{value:.3f}', ha='center', va='bottom', fontsize=12)
    
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('evaluation/plots/overall_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\n  ✓ Confusion matrix plots saved to evaluation/plots/")
    
    # ============ SAVE ALL RESULTS ============
    
    # Save predictions
    np.save('evaluation/results/y_true.npy', y_true)
    np.save('evaluation/results/y_pred.npy', y_pred)
    
    # Save detailed results as JSON
    results = {
        'dataset': 'RAVDESS + TESS',
        'ravdess_samples': len([f for f in all_files if 'RAVDESS' in f]),
        'tess_samples': len([f for f in all_files if 'TESS' in f or 'tess' in f.lower()]),
        'total_samples': len(all_files),
        'test_accuracy': float(test_acc),
        'best_val_accuracy': float(best_val_acc),
        'weighted_precision': float(precision),
        'weighted_recall': float(recall),
        'weighted_f1_score': float(f1),
        'per_class_metrics': {
            class_name: {
                'precision': float(precision_per_class[i]),
                'recall': float(recall_per_class[i]),
                'f1_score': float(f1_per_class[i]),
                'support': int(support[i])
            }
            for i, class_name in enumerate(class_names)
        },
        'confusion_matrix': cm.tolist(),
        'normalized_confusion_matrix': cm_normalized.tolist(),
        'class_names': class_names.tolist(),
        'model_parameters': sum(p.numel() for p in model.parameters())
    }
    
    with open('evaluation/results/audio_evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("\n📁 Results saved:")
    print("   evaluation/results/audio_evaluation_results.json")
    print("   evaluation/results/y_true.npy")
    print("   evaluation/results/y_pred.npy")
    print("   evaluation/plots/confusion_matrix_counts.png")
    print("   evaluation/plots/confusion_matrix_normalized.png")
    print("   evaluation/plots/confusion_matrix_detailed.png")
    print("   evaluation/plots/per_class_metrics.png")
    print("   evaluation/plots/overall_metrics.png")
    
    print("\n" + "="*70)
    print(" TRAINING AND EVALUATION COMPLETE!")
    print("="*70)
    return test_acc, f1, precision, recall

def main():
    """Main function"""
    try:
        print("Starting RAVDESS + TESS combined training...")
        test_acc, f1, precision, recall = train_tess_combined()
        
        if test_acc is None:
            print("\n Training failed - not enough data!")
            return
        
        print(f"\n FINAL RESULTS:")
        print(f"  Test Accuracy: {test_acc:.2f}%")
        print(f"  F1-Score:      {f1*100:.2f}%")
        print(f"  Precision:     {precision*100:.2f}%")
        print(f"  Recall:        {recall*100:.2f}%")
        
        # Performance analysis
        if test_acc > 85:
            print("\n OUTSTANDING! World-class performance!")
        elif test_acc > 80:
            print("\n EXCELLENT! Publication-quality results!")
        elif test_acc > 75:
            print("\n VERY GOOD! Competitive performance!")
        elif test_acc > 70:
            print("\n GOOD! Solid emotion recognition!")
        else:
            print("\n DECENT. Could improve with:")
            print("   1. More TESS data")
            print("   2. Better feature extraction")
            print("   3. Model tuning")
            print("   4. Increase epochs")
            print("   5. Adjust learning rate")
        
    except Exception as e:
        print(f"\n Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()