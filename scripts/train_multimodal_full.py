"""
MULTIMODAL EMOTION RECOGNITION
RAVDESS + CREMA-D with AUDIO + VIDEO
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import librosa
import cv2
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
SR = 16000
DURATION = 2.5
N_MFCC = 40
MAX_FRAMES = 8
IMG_SIZE = 112
BATCH_SIZE = 16
EPOCHS = 20

# ============================================
# AUDIO FEATURE EXTRACTION
# ============================================

def extract_audio_features(audio_path):
    """Extract MFCC features from audio"""
    try:
        audio, _ = librosa.load(audio_path, sr=SR, duration=DURATION, mono=True)
        target_len = int(SR * DURATION)
        
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]
        
        mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=256)
        
        # Fix time dimension
        if mfcc.shape[1] > 125:
            mfcc = mfcc[:, :125]
        elif mfcc.shape[1] < 125:
            pad = ((0, 0), (0, 125 - mfcc.shape[1]))
            mfcc = np.pad(mfcc, pad, mode='constant')
        
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        return torch.FloatTensor(mfcc)
    except:
        return torch.zeros(N_MFCC, 125)

# ============================================
# VIDEO FRAME EXTRACTION
# ============================================

def extract_video_frames(video_path):
    """Extract frames from video"""
    try:
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        frame_count = 0
        
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        while len(frames) < MAX_FRAMES:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Sample every 5th frame
            if frame_count % 5 == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)
                frames.append(transform(pil_img))
            
            frame_count += 1
        
        cap.release()
        
        # Pad if needed
        while len(frames) < MAX_FRAMES:
            frames.append(frames[-1] if frames else torch.zeros(3, IMG_SIZE, IMG_SIZE))
        
        return torch.stack(frames)  # [MAX_FRAMES, 3, IMG_SIZE, IMG_SIZE]
    except:
        return torch.zeros(MAX_FRAMES, 3, IMG_SIZE, IMG_SIZE)

# ============================================
# RAVDESS DATASET (Audio + Video)
# ============================================

class RAVDESSMultimodalDataset(Dataset):
    def __init__(self, df, max_samples=None):
        self.df = df.reset_index(drop=True)
        if max_samples:
            self.df = self.df.head(max_samples)
        
        self.emotion_map = {
            'neutral': 0, 'calm': 1, 'happy': 2, 'sad': 3,
            'angry': 4, 'fearful': 5, 'disgust': 6, 'surprised': 2
        }
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio = extract_audio_features(row['file_path_audio'])
        video = extract_video_frames(row['file_path_video'])
        label = self.emotion_map.get(row['emotion_label'], 0)
        
        return {
            'audio': audio.unsqueeze(0),  # [1, 40, 125]
            'visual': video,  # [8, 3, 112, 112]
            'label': label
        }

# ============================================
# CREMA-D DATASET (Audio + Video)
# ============================================

class CREMADMultimodalDataset(Dataset):
    def __init__(self, audio_dir, video_dir, samples_per_class=200):
        self.audio_dir = Path(audio_dir)
        self.video_dir = Path(video_dir)
        self.file_list = []
        
        self.emotion_map = {
            'ANG': 4, 'DIS': 6, 'FEA': 5,
            'HAP': 2, 'NEU': 0, 'SAD': 3
        }
        
        # Collect balanced samples from AUDIO and VIDEO
        emotion_samples = {e: [] for e in self.emotion_map.values()}
        
        for audio_file in self.audio_dir.glob("*.wav"):
            parts = audio_file.stem.split('_')
            if len(parts) >= 3 and parts[2] in self.emotion_map:
                emotion = self.emotion_map[parts[2]]
                
                # Find matching video file (now MP4!)
                video_file = self.video_dir / f"{audio_file.stem}.mp4"
                
                if video_file.exists():
                    if len(emotion_samples[emotion]) < samples_per_class:
                        emotion_samples[emotion].append((audio_file, video_file))
        
        for emotion, files in emotion_samples.items():
            for audio_file, video_file in files:
                self.file_list.append((str(audio_file), str(video_file), emotion))
        
        print(f"CREMA-D: Loaded {len(self.file_list)} samples")
        for emotion in sorted(set([e for _, _, e in self.file_list])):
            count = sum(1 for _, _, e in self.file_list if e == emotion)
            emotion_names = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fear', 'disgust']
            print(f"  {emotion_names[emotion]}: {count}")
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        audio_path, video_path, label = self.file_list[idx]
        audio = extract_audio_features(audio_path)
        video = extract_video_frames(video_path)
        
        return {
            'audio': audio.unsqueeze(0),
            'visual': video,
            'label': label
        }

# ============================================
# MULTIMODAL TRANSFORMER MODEL
# ============================================

class AudioEncoder(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(40, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1)
        )
        self.proj = nn.Linear(128, hidden_dim)
    
    def forward(self, x):
        x = x.squeeze(1)  # [batch, 40, time]
        x = self.conv(x).squeeze(-1)
        return self.proj(x)

class VisualEncoder(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.proj = nn.Linear(128, hidden_dim)
    
    def forward(self, x):
        batch, frames, c, h, w = x.shape
        x = x.view(batch * frames, c, h, w)
        x = self.conv(x).view(batch, frames, -1)
        x = x.mean(dim=1)  # Average over frames
        return self.proj(x)

class MultimodalFusion(nn.Module):
    def __init__(self, num_classes=7, hidden_dim=128):
        super().__init__()
        self.audio_encoder = AudioEncoder(hidden_dim)
        self.visual_encoder = VisualEncoder(hidden_dim)
        
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, audio, visual):
        audio_feat = self.audio_encoder(audio)
        visual_feat = self.visual_encoder(visual)
        combined = torch.cat([audio_feat, visual_feat], dim=1)
        return self.fusion(combined)

# ============================================
# TRAINING FUNCTION
# ============================================

def collate_fn(batch):
    """Custom collate function"""
    audio = torch.stack([item['audio'] for item in batch])
    visual = torch.stack([item['visual'] for item in batch])
    labels = torch.tensor([item['label'] for item in batch])
    return {'audio': audio, 'visual': visual, 'label': labels}

def train():
    print("="*70)
    print("MULTIMODAL EMOTION RECOGNITION")
    print("RAVDESS + CREMA-D (Audio + Video)")
    print("="*70)
    
    project_root = Path.cwd()
    splits_dir = project_root / "data" / "splits"
    
    # Load RAVDESS
    print("\n1. Loading RAVDESS...")
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    
    ravdess_train = RAVDESSMultimodalDataset(train_df, max_samples=400)
    ravdess_val = RAVDESSMultimodalDataset(val_df, max_samples=100)
    print(f"   Train: {len(ravdess_train)}, Val: {len(ravdess_val)}")
    
    # Load CREMA-D
    print("\n2. Loading CREMA-D...")
    cremad_audio = project_root / "data" / "raw" / "CREMA-D" / "AudioWAV"
    cremad_video = project_root / "data" / "raw" / "CREMA-D" / "VideoFLV"  # Your MP4 files location
    
    if cremad_audio.exists() and cremad_video.exists():
        cremad_full = CREMADMultimodalDataset(cremad_audio, cremad_video, samples_per_class=150)
        train_size = int(0.8 * len(cremad_full))
        val_size = len(cremad_full) - train_size
        cremad_train, cremad_val = torch.utils.data.random_split(cremad_full, [train_size, val_size])
        print(f"   Train: {len(cremad_train)}, Val: {len(cremad_val)}")
    else:
        print("   CREMA-D not found!")
        cremad_train, cremad_val = None, None
    
    # Combine datasets
    from torch.utils.data import ConcatDataset
    train_dataset = ConcatDataset([ravdess_train, cremad_train]) if cremad_train else ravdess_train
    val_dataset = ConcatDataset([ravdess_val, cremad_val]) if cremad_val else ravdess_val
    
    print(f"\n3. Combined Dataset:")
    print(f"   Total Train: {len(train_dataset)} samples")
    print(f"   Total Val: {len(val_dataset)} samples")
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)
    
    # Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n4. Using device: {device}")
    
    model = MultimodalFusion(num_classes=7, hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.CrossEntropyLoss()
    
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training loop
    best_acc = 0
    print("\n5. Training started...\n")
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_correct, train_total = 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch in pbar:
            audio = batch['audio'].to(device)
            visual = batch['visual'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            output = model(audio, visual)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
            
            _, pred = output.max(1)
            train_total += labels.size(0)
            train_correct += pred.eq(labels).sum().item()
            
            pbar.set_postfix({'acc': f'{100.*train_correct/train_total:.1f}%'})
        
        train_acc = 100 * train_correct / train_total
        
        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                audio = batch['audio'].to(device)
                visual = batch['visual'].to(device)
                labels = batch['label'].to(device)
                output = model(audio, visual)
                _, pred = output.max(1)
                val_total += labels.size(0)
                val_correct += pred.eq(labels).sum().item()
        
        val_acc = 100 * val_correct / val_total if val_total > 0 else 0
        scheduler.step(val_acc)
        
        print(f"Epoch {epoch+1}: Train={train_acc:.1f}%, Val={val_acc:.1f}%, LR={optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = project_root / "experiments" / "multimodal_fusion" / "best_model.pth"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"   ✓ Saved model (val_acc: {val_acc:.1f}%)")
        
        # Early stopping
        if val_acc > 75 and epoch > 5:
            print(f"\n🎯 Excellent accuracy! Stopping early.")
            break
    
    print("\n" + "="*70)
    print(f"✅ TRAINING COMPLETE!")
    print(f"📊 Best Validation Accuracy: {best_acc:.1f}%")
    print("="*70)
    
    return best_acc

if __name__ == "__main__":
    acc = train()
    print(f"\n🎯 Final Result: {acc:.1f}% accuracy")