# test_model.py
import torch
import numpy as np
from pathlib import Path
import sys

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

try:
    # Try import from src/models/transformers/
    from src.models.transformers.multimodal_transformer import MultimodalTransformer
    print("✓ Imported from src.models.transformers")
except ImportError:
    try:
        # Try direct import
        from models.transformers.multimodal_transformer import MultimodalTransformer
        print("✓ Imported from models.transformers")
    except ImportError as e:
        print(f"Import error: {e}")
        print("\nLooking for the module...")
        
        # Show what's available
        import os
        models_dir = project_root / "src" / "models"
        if models_dir.exists():
            print(f"Models directory exists: {models_dir}")
            for root, dirs, files in os.walk(models_dir):
                level = root.replace(str(models_dir), '').count(os.sep)
                indent = ' ' * 2 * level
                print(f'{indent}{os.path.basename(root)}/')
                subindent = ' ' * 2 * (level + 1)
                for file in files:
                    if file.endswith('.py'):
                        print(f'{subindent}{file}')
        sys.exit(1)

def test_model():
    model_path = project_root / "experiments" / "transformer_fusion" / "multimodal_transformer.pth"
    
    if not model_path.exists():
        print(f"❌ Model not found at: {model_path}")
        print(f"Looking for model in: {model_path.parent}")
        
        # List files in experiments directory
        exp_dir = project_root / "experiments"
        if exp_dir.exists():
            print("\nAvailable experiment directories:")
            for item in exp_dir.iterdir():
                if item.is_dir():
                    print(f"  - {item.name}/")
                    for file in item.iterdir():
                        if file.suffix in ['.pth', '.pt']:
                            print(f"    * {file.name}")
        return None
    
    print(f"✓ Model found at: {model_path}")
    
    # Check file size
    file_size = model_path.stat().st_size / (1024 * 1024)  # MB
    print(f"✓ Model file size: {file_size:.2f} MB")
    
    # Load checkpoint
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        print(f"✓ Checkpoint loaded successfully")
        
        # Show checkpoint keys
        print(f"✓ Checkpoint keys: {list(checkpoint.keys())}")
        
        # Check model state dict
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print(f"✓ Model state dict keys: {len(state_dict)} parameters")
            
            # Show first few keys
            print("\nFirst few parameter names:")
            for i, key in enumerate(list(state_dict.keys())[:5]):
                print(f"  {i+1}. {key}: {state_dict[key].shape}")
        
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        return None
    
    # Create model with default architecture
    try:
        model = MultimodalTransformer(
            num_classes=8,
            hidden_dim=128,
            num_heads=4,
            num_layers=2,
            dropout=0.1
        )
        print(f"✓ Model created with architecture:")
        print(f"  - Num classes: 8")
        print(f"  - Hidden dim: 128")
        print(f"  - Num heads: 4")
        print(f"  - Num layers: 2")
        
    except Exception as e:
        print(f" Error creating model: {e}")
        return None
    
    # Load weights
    try:
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print(" Model weights loaded successfully")
    except Exception as e:
        print(f" Error loading weights: {e}")
        print("\nTrying to match keys...")
        
        # Show mismatch between model and checkpoint
        model_keys = set(model.state_dict().keys())
        checkpoint_keys = set(checkpoint['model_state_dict'].keys())
        
        print(f"Model has {len(model_keys)} parameters")
        print(f"Checkpoint has {len(checkpoint_keys)} parameters")
        
        missing_in_model = checkpoint_keys - model_keys
        missing_in_checkpoint = model_keys - checkpoint_keys
        
        if missing_in_model:
            print(f"\nMissing in model (first 5):")
            for key in list(missing_in_model)[:5]:
                print(f"  - {key}")
        
        if missing_in_checkpoint:
            print(f"\nMissing in checkpoint (first 5):")
            for key in list(missing_in_checkpoint)[:5]:
                print(f"  - {key}")
        
        return None
    
    # Test with random inputs
    print("\n" + "="*50)
    print("Testing model with random inputs...")
    print("="*50)
    
    try:
        # Create dummy inputs matching expected shapes
        dummy_audio = torch.randn(1, 120, 50)  # [batch, features, time]
        dummy_video = torch.randn(1, 8, 3, 112, 112)  # [batch, frames, channels, height, width]
        
        print(f"Input shapes:")
        print(f"  Audio: {dummy_audio.shape}")
        print(f"  Video: {dummy_video.shape}")
        
        with torch.no_grad():
            outputs = model(dummy_audio, dummy_video)
            probs = torch.softmax(outputs, dim=1)
            
            print(f"\nOutput shape: {outputs.shape}")
            print(f"\nRaw outputs (logits):")
            print(outputs[0])
            
            print(f"\nProbabilities:")
            emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
            for i, (emotion, prob) in enumerate(zip(emotions, probs[0])):
                print(f"  {emotion:10}: {prob.item():.4f} ({prob.item()*100:.1f}%)")
            
            predicted_idx = torch.argmax(probs).item()
            confidence = probs[0][predicted_idx].item()
            
            print(f"\nPredicted emotion: {emotions[predicted_idx]} (index: {predicted_idx})")
            print(f"Confidence: {confidence:.4f} ({confidence*100:.1f}%)")
            
            # Check if all probabilities sum to ~1
            prob_sum = probs.sum().item()
            print(f"\nSum of probabilities: {prob_sum:.6f}")
            
            # Check if model is biased (e.g., always predicting "happy")
            print(f"\nDistribution check:")
            max_prob = probs.max().item()
            min_prob = probs.min().item()
            mean_prob = probs.mean().item()
            
            print(f"  Max probability: {max_prob:.4f}")
            print(f"  Min probability: {min_prob:.4f}")
            print(f"  Mean probability: {mean_prob:.4f}")
            print(f"  Std deviation: {probs.std().item():.4f}")
            
            # If all probabilities are similar, model might be untrained
            if max_prob - min_prob < 0.1:
                print(" Warning: Model outputs are nearly uniform - may be untrained or have issues")
            
            # If one class dominates significantly
            if max_prob > 0.9:
                print(f"  Warning: Model is very confident in one class")
        
        return model
        
    except Exception as e:
        print(f" Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    model = test_model()
    
    if model:
        print("\n" + "="*50)
        print(" Model test completed successfully!")
        print("="*50)
        
        # Additional diagnostics
        print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")
        print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    else:
        print("\n" + "="*50)
        print(" Model test failed!")
        print("="*50)