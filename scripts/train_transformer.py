"""
Script to train multimodal transformer
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from models.transformers.multimodal_transformer import main

if __name__ == "__main__":
    print("Training Multimodal Transformer Model...")
    main()