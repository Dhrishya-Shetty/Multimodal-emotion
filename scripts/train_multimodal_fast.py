"""
FAST Multimodal Training - Balanced Subset for CPU
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import pandas as pd
import numpy as np
from tqdm import tqdm
import random

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from data.multidataset_loader_video import create_multimodal_dataloaders, custom_collate_fn
from models.transformers.multimodal_transformer_multidataset import MultimodalTransformer

def create_balanced_subset(full_dataset, samples_per_class=40):
    """
    Create balanced subset with equal samples per emotion class
    """
    # Collect indices by class
    class_indices = {i: [] for i in range(7)}
    
    print("Collecting samples by class...")
    for idx in range(min(len(full_dataset), 2000)):  # Limit scan for speed
        try:
            sample = full_dataset[idx]
            label = sample['label']
            if isinstance(label, torch.Tensor):
                label = label.item()
            if label in class_indices:
                class_indices[label].append(idx)
        except Exception as e:
            continue
    
    # Select balanced samples
    selected_indices = []
    for class_id, indices in class_indices.items():
        n_samples = min(samples_per_class, len(indices))
        if n_samples > 0:
            selected_indices.extend(random.sample(indices, n_samples))
            print(f"Class {class_id}: selected {n_samples}/{len(indices)} samples")
    
    random.shuffle(selected_indices)
    print(f"Total selected: {len(selected_indices)} samples")
    return Subset(full_dataset, selected_indices)

def train_fast():
    """Fast training with balanced subset"""
    
    device = torch.device('cpu')
    print(f"Using device: {device}")
    
    project_root = Path.cwd()
    splits_dir = project_root / "data" / "splits"
    
    # Load RAVDESS splits (use smaller subset)
    train_df = pd.read_csv(splits_dir / "train_split.csv").head(300)  # Only 300 RAVDESS samples
    val_df = pd.read_csv(splits_dir / "val_split.csv").head(80)
    test_df = pd.read_csv(splits_dir / "test_split.csv").head(80)
    
    # Paths to datasets
    tess_dir = project_root / "data" / "raw" / "TESS"
    cremad_audio = project_root / "data" / "raw" / "CREMA-D" / "AudioWAV"
    cremad_video = project_root / "data" / "raw" / "CREMA-D" / "VideoFLV"
    
    print("="*60)
    print("FAST MULTIMODAL TRAINING (BALANCED SUBSET)")
    print("="*60)
    
    # Create datasets
    from data.multidataset_loader_video import CombinedMultiModalDataset
    
    # Training data (use limited samples for speed)
    print("\nCreating training dataset...")
    train_dataset = CombinedMultiModalDataset(
        ravdess_df=train_df,
        tess_dir=tess_dir,
        cremad_audio_dir=cremad_audio,
        cremad_video_dir=cremad_video,
        max_samples=800  # Limit total samples
    )
    
    # Create balanced subset
    print("\nCreating balanced subset...")
    balanced_train = create_balanced_subset(train_dataset, samples_per_class=30)
    
    if len(balanced_train) == 0:
        print("ERROR: No training samples found!")
        return 0
    
    # Validation dataset
    print("\nCreating validation dataset...")
    val_dataset = CombinedMultiModalDataset(
        ravdess_df=val_df,
        tess_dir=None,  # Skip TESS for validation
        cremad_audio_dir=cremad_audio,
        cremad_video_dir=cremad_video,
        max_samples=200
    )
    
    # Test dataset (RAVDESS only)
    from data.multidataset_loader_video import RAVDESSMultimodalDataset
    test_dataset = RAVDESSMultimodalDataset(test_df)
    
    # Create loaders
    batch_size = 8  # Smaller batch for CPU
    train_loader = DataLoader(balanced_train, batch_size=batch_size, shuffle=True, 
                              collate_fn=custom_collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=custom_collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             collate_fn=custom_collate_fn, num_workers=0)
    
    print(f"\n✓ Train: {len(balanced_train)} samples")
    print(f"✓ Val: {len(val_dataset)} samples")
    print(f"✓ Test: {len(test_dataset)} samples")
    
    # Create model (smaller for CPU)
    model = MultimodalTransformer(num_classes=7, hidden_dim=64, num_heads=2, num_layers=1).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Higher LR
    
    # Training
    best_val_acc = 0
    num_epochs = 10
    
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
            
            train_acc = 100. * train_correct / train_total
            pbar.set_postfix({'loss': f'{loss.item():.3f}', 'acc': f'{train_acc:.1f}%'})
        
        train_acc = 100. * train_correct / train_total
        avg_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                audio = batch['audio'].to(device)
                visual = batch['visual'].to(device)
                labels = batch['label'].to(device)
                outputs = model(audio, visual)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total if val_total > 0 else 0
        
        print(f"\nEpoch {epoch+1}: Loss={avg_loss:.4f}, Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%")
        
        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = project_root / "experiments/transformer_fusion/fast_model.pth"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"✓ Saved best model (val_acc: {val_acc:.2f}%)")
    
    # Test evaluation
    print("\n" + "="*60)
    print("TEST EVALUATION")
    print("="*60)
    
    if len(test_loader) > 0:
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for batch in test_loader:
                audio = batch['audio'].to(device)
                visual = batch['visual'].to(device)
                labels = batch['label'].to(device)
                outputs = model(audio, visual)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
        
        test_acc = 100. * test_correct / test_total if test_total > 0 else 0
        print(f"\n🎯 Final Test Accuracy: {test_acc:.2f}%")
    else:
        print("No test data available")
        test_acc = 0
    
    return test_acc

if __name__ == "__main__":
    print("="*70)
    print("FAST MULTIMODAL TRAINING")
    print("="*70)
    acc = train_fast()
    print(f"\n✅ Training Complete! Accuracy: {acc:.2f}%")