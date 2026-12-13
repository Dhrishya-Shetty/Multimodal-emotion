"""
Optimized training for CREMA-D + RAVDESS + TESS
Uses smaller batches and balanced sampling
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
import pandas as pd
import numpy as np
from tqdm import tqdm
import random
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from data.multidataset_loader_video import (
    CombinedMultiModalDataset, custom_collate_fn, 
    RAVDESSMultimodalDataset, CREMADMultimodalDataset
)
from models.transformers.multimodal_transformer_multidataset import MultimodalTransformer

def create_balanced_subset(dataset, samples_per_class=100):
    """Create balanced subset with equal samples per emotion"""
    print("Creating balanced subset...")
    
    # Collect indices by class
    class_indices = {i: [] for i in range(7)}
    
    # Sample a subset first for speed
    sample_size = min(5000, len(dataset))
    indices = random.sample(range(len(dataset)), sample_size)
    
    for idx in indices:
        try:
            sample = dataset[idx]
            label = sample['label']
            if isinstance(label, torch.Tensor):
                label = label.item()
            if 0 <= label < 7:
                class_indices[label].append(idx)
        except Exception as e:
            continue
    
    # Print class distribution
    print("Class distribution in dataset:")
    emotion_names = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fear', 'disgust']
    for class_id, indices in class_indices.items():
        print(f"  {emotion_names[class_id]}: {len(indices)} samples")
    
    # Select balanced samples
    selected_indices = []
    for class_id, indices in class_indices.items():
        n_samples = min(samples_per_class, len(indices))
        if n_samples > 0:
            selected_indices.extend(random.sample(indices, n_samples))
            print(f"Selected {n_samples} samples from {emotion_names[class_id]}")
    
    random.shuffle(selected_indices)
    print(f"Total selected: {len(selected_indices)} samples")
    
    return Subset(dataset, selected_indices)

def train_optimized():
    """Optimized training for large dataset"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    project_root = Path.cwd()
    splits_dir = project_root / "data" / "splits"
    
    # Load RAVDESS splits
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    test_df = pd.read_csv(splits_dir / "test_split.csv")
    
    # Paths to datasets
    tess_dir = project_root / "data" / "raw" / "TESS"
    cremad_audio = project_root / "data" / "raw" / "CREMA-D" / "AudioWAV"
    cremad_video = project_root / "data" / "raw" / "CREMA-D" / "VideoFLV"
    
    print("="*60)
    print("OPTIMIZED MULTIMODAL TRAINING")
    print("="*60)
    
    # Create training dataset with balanced sampling
    print("\n1. Loading CREMA-D dataset...")
    cremad_dataset = CREMADMultimodalDataset(cremad_audio, cremad_video, max_frames=4)
    
    # Sample CREMA-D (use 20% for training to save time)
    cremad_samples = min(3000, len(cremad_dataset))
    cremad_indices = random.sample(range(len(cremad_dataset)), cremad_samples)
    cremad_subset = Subset(cremad_dataset, cremad_indices)
    print(f"Using {len(cremad_subset)} CREMA-D samples")
    
    # Load RAVDESS
    print("\n2. Loading RAVDESS dataset...")
    ravdess_dataset = RAVDESSMultimodalDataset(train_df, max_frames=4)
    print(f"Using {len(ravdess_dataset)} RAVDESS samples")
    
    # Load TESS if available
    tess_dataset = None
    if tess_dir and tess_dir.exists():
        from data.multidataset_loader_video import TESSDataset
        tess_dataset = TESSDataset(tess_dir)
        if len(tess_dataset) > 0:
            print(f"Using {len(tess_dataset)} TESS samples")
    
    # Combine datasets manually (more control)
    combined_list = []
    
    # Add CREMA-D
    for idx in range(len(cremad_subset)):
        item = cremad_subset[idx]
        combined_list.append(item)
    
    # Add RAVDESS
    for idx in range(len(ravdess_dataset)):
        item = ravdess_dataset[idx]
        combined_list.append(item)
    
    # Add TESS
    if tess_dataset and len(tess_dataset) > 0:
        for idx in range(min(500, len(tess_dataset))):
            item = tess_dataset[idx]
            combined_list.append(item)
    
    print(f"\nTotal combined samples: {len(combined_list)}")
    
    # Create a simple wrapper dataset
    class ListDataset(torch.utils.data.Dataset):
        def __init__(self, data_list):
            self.data_list = data_list
        
        def __len__(self):
            return len(self.data_list)
        
        def __getitem__(self, idx):
            return self.data_list[idx]
    
    full_dataset = ListDataset(combined_list)
    
    # Split into train/val
    val_size = int(0.1 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # Create balanced subset for training
    print("\n3. Creating balanced training subset...")
    balanced_train = create_balanced_subset(train_dataset, samples_per_class=150)
    
    # Validation dataset
    val_dataset_balanced = create_balanced_subset(val_dataset, samples_per_class=50)
    
    # Test dataset (RAVDESS only)
    test_dataset = RAVDESSMultimodalDataset(test_df, max_frames=4)
    
    # Create loaders
    batch_size = 16
    train_loader = DataLoader(balanced_train, batch_size=batch_size, shuffle=True, 
                              collate_fn=custom_collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset_balanced, batch_size=batch_size, shuffle=False,
                            collate_fn=custom_collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             collate_fn=custom_collate_fn, num_workers=0)
    
    print(f"\n✓ Train: {len(balanced_train)} samples ({len(train_loader)} batches)")
    print(f"✓ Val: {len(val_dataset_balanced)} samples ({len(val_loader)} batches)")
    print(f"✓ Test: {len(test_dataset)} samples ({len(test_loader)} batches)")
    
    # Create model (no transformer - use simpler for speed)
    class SimpleMultimodalModel(nn.Module):
        def __init__(self, num_classes=7):
            super().__init__()
            # Audio branch
            self.audio_conv = nn.Sequential(
                nn.Conv1d(40, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1)
            )
            # Visual branch  
            self.visual_conv = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))
            )
            # Fusion
            self.fusion = nn.Sequential(
                nn.Linear(128 + 128, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes)
            )
        
        def forward(self, audio, visual):
            # Audio: [batch, 40, time]
            audio_feat = self.audio_conv(audio).squeeze(-1)  # [batch, 128]
            
            # Visual: [batch, frames, 3, H, W]
            batch, frames, c, h, w = visual.shape
            visual = visual.view(batch * frames, c, h, w)
            visual_feat = self.visual_conv(visual).view(batch, frames, -1)
            visual_feat = visual_feat.mean(dim=1)  # Average over frames
            
            # Concatenate and classify
            combined = torch.cat([audio_feat, visual_feat], dim=1)
            return self.fusion(combined)
    
    model = SimpleMultimodalModel(num_classes=7).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training
    best_val_acc = 0
    num_epochs = 15
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_correct = 0
        train_total = 0
        train_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch in pbar:
            audio = batch['audio'].to(device)
            visual = batch['visual'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(audio, visual)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.3f}',
                'acc': f'{100.*train_correct/train_total:.1f}%'
            })
        
        train_acc = 100. * train_correct / train_total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                audio = batch['audio'].to(device)
                visual = batch['visual'].to(device)
                labels = batch['label'].to(device)
                outputs = model(audio, visual)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total if val_total > 0 else 0
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        
        scheduler.step(avg_val_loss)
        
        print(f"\nEpoch {epoch+1}: Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%, LR={optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = project_root / "experiments/transformer_fusion/optimized_model.pth"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc
            }, save_path)
            print(f"✓ Saved best model (val_acc: {val_acc:.2f}%)")
    
    # Test evaluation
    print("\n" + "="*60)
    print("TEST EVALUATION")
    print("="*60)
    
    model.eval()
    test_correct = 0
    test_total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            audio = batch['audio'].to(device)
            visual = batch['visual'].to(device)
            labels = batch['label'].to(device)
            outputs = model(audio, visual)
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    test_acc = 100. * test_correct / test_total if test_total > 0 else 0
    
    # Print detailed results
    from sklearn.metrics import classification_report
    emotion_names = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fear', 'disgust']
    print(f"\n🎯 Test Accuracy: {test_acc:.2f}%")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=emotion_names))
    
    return test_acc

if __name__ == "__main__":
    print("="*70)
    print("OPTIMIZED MULTIMODAL TRAINING ON CREMA-D + RAVDESS")
    print("="*70)
    print("\nThis will train on balanced samples from both datasets.")
    print("Expected time: 30-45 minutes on CPU")
    print("="*70)
    
    acc = train_optimized()
    print(f"\n✅ Training Complete! Final Accuracy: {acc:.2f}%")