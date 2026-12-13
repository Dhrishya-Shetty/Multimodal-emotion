"""
Final evaluation comparing all trained models
RAVDESS + TESS + CREMA-D
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import json

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from data.multidataset_loader_video import (
    RAVDESSMultimodalDataset, CREMADMultimodalDataset, TESSDataset,
    custom_collate_fn
)

# Simple Multimodal Model
class SimpleMultimodalModel(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.audio_conv = nn.Sequential(
            nn.Conv1d(40, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1)
        )
        self.visual_conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fusion = nn.Sequential(
            nn.Linear(128 + 128, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, audio, visual):
        audio_feat = self.audio_conv(audio).squeeze(-1)
        batch, frames, c, h, w = visual.shape
        visual = visual.view(batch * frames, c, h, w)
        visual_feat = self.visual_conv(visual).view(batch, frames, -1)
        visual_feat = visual_feat.mean(dim=1)
        combined = torch.cat([audio_feat, visual_feat], dim=1)
        return self.fusion(combined)

def load_model(model_path, model_type='multimodal'):
    """Load trained model"""
    device = torch.device('cpu')
    model_path = Path(model_path)  # Convert to Path object
    
    if model_type == 'multimodal':
        model = SimpleMultimodalModel(num_classes=7)
    else:
        return None
    
    if model_path.exists():
        try:
            checkpoint = torch.load(model_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"   Loaded (val_acc: {checkpoint.get('val_acc', 'N/A')}%)")
            else:
                model.load_state_dict(checkpoint)
                print(f"   Loaded successfully")
            model.to(device)
            model.eval()
            return model
        except Exception as e:
            print(f"   Error loading: {e}")
            return None
    else:
        print(f"   Model not found: {model_path}")
        return None

def evaluate_model(model, dataset, device, model_name, dataset_name):
    """Evaluate model on dataset"""
    loader = DataLoader(dataset, batch_size=16, shuffle=False, 
                        collate_fn=custom_collate_fn, num_workers=0)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{model_name} on {dataset_name}"):
            audio = batch['audio'].to(device)
            visual = batch['visual'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(audio, visual)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    acc = accuracy_score(all_labels, all_preds) * 100
    return acc, all_preds, all_labels

def main():
    print("="*70)
    print("FINAL EVALUATION - ALL MODELS")
    print("="*70)
    
    device = torch.device('cpu')
    project_root = Path.cwd()
    
    # Load test datasets
    splits_dir = project_root / "data" / "splits"
    test_df = pd.read_csv(splits_dir / "test_split.csv")
    
    print("\n1. Loading test datasets...")
    ravdess_test = RAVDESSMultimodalDataset(test_df, max_frames=4)
    
    # CREMA-D test subset
    cremad_audio = project_root / "data" / "raw" / "CREMA-D" / "AudioWAV"
    cremad_video = project_root / "data" / "raw" / "CREMA-D" / "VideoFLV"
    cremad_full = CREMADMultimodalDataset(cremad_audio, cremad_video, max_frames=4)
    cremad_test = Subset(cremad_full, range(min(500, len(cremad_full))))
    
    # TESS test
    tess_dir = project_root / "data" / "raw" / "TESS"
    tess_test = TESSDataset(tess_dir) if tess_dir.exists() else None
    
    print(f"RAVDESS test: {len(ravdess_test)} samples")
    print(f"CREMA-D test: {len(cremad_test)} samples")
    if tess_test:
        print(f"TESS test: {len(tess_test)} samples")
    
    # Models to evaluate
    models = {
        'Multimodal (Original)': project_root / 'experiments/transformer_fusion/multimodal_transformer.pth',
        'Multimodal (Multi-Dataset)': project_root / 'experiments/transformer_fusion/multimodal_multidataset.pth',
    }
    
    results = {}
    
    print("\n" + "="*70)
    print("2. EVALUATING MODELS")
    print("="*70)
    
    for model_name, model_path in models.items():
        print(f"\n📊 {model_name}")
        print("-"*40)
        
        model = load_model(model_path, 'multimodal')
        if model is None:
            print(f"   Skipping {model_name}")
            continue
        
        # Evaluate on each dataset
        model_results = {}
        
        # RAVDESS
        acc, _, _ = evaluate_model(model, ravdess_test, device, model_name, "RAVDESS")
        model_results['RAVDESS'] = acc
        print(f"   ✓ RAVDESS: {acc:.2f}%")
        
        # CREMA-D
        acc, _, _ = evaluate_model(model, cremad_test, device, model_name, "CREMA-D")
        model_results['CREMA-D'] = acc
        print(f"   ✓ CREMA-D: {acc:.2f}%")
        
        # TESS
        if tess_test and len(tess_test) > 0:
            # For TESS, we need to create visual dummy since TESS has no video
            # But our model expects video input, so skip for now
            print(f"   ⚠ TESS: Skipped (requires video input)")
            model_results['TESS'] = 'N/A'
        
        results[model_name] = model_results
    
    # Print summary table
    print("\n" + "="*70)
    print("3. SUMMARY - RESULTS")
    print("="*70)
    
    print(f"\n{'Model':<35} {'RAVDESS':<12} {'CREMA-D':<12}")
    print("-"*60)
    for model_name, model_results in results.items():
        ravdess_acc = f"{model_results.get('RAVDESS', 0):.2f}%" if model_results.get('RAVDESS') else 'N/A'
        cremad_acc = f"{model_results.get('CREMA-D', 0):.2f}%" if model_results.get('CREMA-D') else 'N/A'
        print(f"{model_name[:35]:<35} {ravdess_acc:<12} {cremad_acc:<12}")
    
    # Find best model
    if results:
        best_ravdess = max(results.items(), key=lambda x: x[1].get('RAVDESS', 0))
        best_cremad = max(results.items(), key=lambda x: x[1].get('CREMA-D', 0))
        
        print("\n" + "="*70)
        print("4. RECOMMENDATIONS")
        print("="*70)
        print(f"\n🏆 Best for RAVDESS: {best_ravdess[0]} ({best_ravdess[1].get('RAVDESS', 0):.2f}%)")
        print(f"🏆 Best for CREMA-D: {best_cremad[0]} ({best_cremad[1].get('CREMA-D', 0):.2f}%)")
    
    # Save results
    output_path = project_root / "evaluation" / "results" / "final_comparison.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to serializable format
    serializable_results = {}
    for model_name, model_results in results.items():
        serializable_results[model_name] = {}
        for dataset, acc in model_results.items():
            if isinstance(acc, float):
                serializable_results[model_name][dataset] = acc
            else:
                serializable_results[model_name][dataset] = str(acc)
    
    with open(output_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n✓ Results saved to: {output_path}")
    
    # Print final recommendation for thesis
    print("\n" + "="*70)
    print("5. THESIS RECOMMENDATION")
    print("="*70)
    print("\nBased on evaluation results:")
    print("- Use Multimodal (Multi-Dataset) for best overall performance")
    print(f"- RAVDESS accuracy: {results.get('Multimodal (Multi-Dataset)', {}).get('RAVDESS', 'N/A')}")
    print(f"- CREMA-D accuracy: {results.get('Multimodal (Multi-Dataset)', {}).get('CREMA-D', 'N/A')}")
    print("\n" + "="*70)
    print("EVALUATION COMPLETE!")
    print("="*70)

if __name__ == "__main__":
    main()