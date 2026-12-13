"""
Test all demo components
"""
import sys
from pathlib import Path

project_root = Path.cwd()
sys.path.insert(0, str(project_root / "src"))

print("Testing Adaptive HCI Demo Components...")

# Test 1: HCI logic
try:
    from demo.adaptive_hci import EmotionHCI
    hci = EmotionHCI(model_path=None)
    print("✓ HCI system initialized")
    
    # Test emotion detection
    result = hci.process_interaction()
    print(f"✓ Emotion detection: {result['detection']['emotion']}")
    
except Exception as e:
    print(f"✗ HCI test failed: {e}")

# Test 2: Model loading
try:
    model_path = project_root / "experiments" / "transformer_fusion" / "multimodal_transformer.pth"
    if model_path.exists():
        from models.transformers.multimodal_transformer import MultimodalTransformer
        model = MultimodalTransformer(num_classes=8, hidden_dim=128)
        print("✓ Model architecture loaded")
    else:
        print("⚠ Model file not found (run training first)")
except Exception as e:
    print(f"✗ Model test failed: {e}")

# Test 3: Streamlit components
try:
    import streamlit
    print("✓ Streamlit installed")
except ImportError:
    print("⚠ Streamlit not installed (pip install streamlit)")

print("\n" + "="*60)
print("DEMO READINESS CHECK")
print("="*60)
print("\nTo run demos:")
print("1. Console demo: python scripts/run_hci_demo.py")
print("2. Web demo: python scripts/run_streamlit.py")
print("\nFor webcam demo, ensure webcam is connected.")