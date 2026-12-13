"""
Simple training with fixed CREMA-D loader
"""
import sys
from pathlib import Path

# Add project root to path FIRST
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
import pandas as pd
from tqdm import tqdm

# Now import (note: no 'src.' prefix)
from data.multidataset_loader_video import RAVDESSMultimodalDataset, custom_collate_fn
from data.cremad_fixed_loader import FixedCREMADDataset

class SimpleAudioCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = self.gap(x).view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("="*60)
    print("TRAINING WITH FIXED CREMA-D LOADER")
    print(f"Using device: {device}")
    print("="*60)
    
    # Load RAVDESS
    splits_dir = project_root / "data" / "splits"
    train_df = pd.read_csv(splits_dir / "train_split.csv").head(500)
    print(f"\nLoading RAVDESS: {len(train_df)} samples")
    ravdess_dataset = RAVDESSMultimodalDataset(train_df, max_frames=4)
    
    # Load CREMA-D (fixed)
    cremad_audio = project_root / "data" / "raw" / "CREMA-D" / "AudioWAV"
    cremad_video = project_root / "data" / "raw" / "CREMA-D" / "VideoFLV"
    print(f"\nLoading CREMA-D...")
    cremad_dataset = FixedCREMADDataset(cremad_audio, cremad_video, max_frames=4)
    
    # Combine datasets
    combined = ConcatDataset([ravdess_dataset, cremad_dataset])
    print(f"\nTotal combined samples: {len(combined)}")
    
    # Split
    train_size = int(0.8 * len(combined))
    val_size = len(combined) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(combined, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=custom_collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=custom_collate_fn, num_workers=0)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Model
    model = SimpleAudioCNN(num_classes=7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # Train
    best_val_acc = 0
    for epoch in range(15):
        model.train()
        correct, total = 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/15")
        for batch in pbar:
            audio = batch['audio'].unsqueeze(1).to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            output = model(audio)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
            
            _, pred = output.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
            pbar.set_postfix({'acc': f'{100.*correct/total:.1f}%'})
        
        train_acc = 100 * correct / total
        
        # Validate
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                audio = batch['audio'].unsqueeze(1).to(device)
                labels = batch['label'].to(device)
                output = model(audio)
                _, pred = output.max(1)
                val_total += labels.size(0)
                val_correct += pred.eq(labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        
        print(f"Epoch {epoch+1}: Train={train_acc:.1f}%, Val={val_acc:.1f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), project_root / "experiments/combined_audio/best_model.pth")
            print(f"✓ Saved model (val_acc: {val_acc:.1f}%)")
        
        if val_acc > 70:
            print(f"\n🎯 Target reached! Accuracy: {val_acc:.1f}%")
            break
    
    print(f"\n✅ Training complete! Best validation accuracy: {best_val_acc:.1f}%")

if __name__ == "__main__":
    main()