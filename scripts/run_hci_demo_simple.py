"""
Run simplified adaptive HCI demo
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from demo.adaptive_hci_simple import main

if __name__ == "__main__":
    print("Starting Adaptive HCI Demo (Simplified)...")
    main()