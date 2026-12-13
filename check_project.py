"""
Check project structure and fix paths
"""
import os
import sys
from pathlib import Path

print("=" * 60)
print("PROJECT STRUCTURE CHECK")
print("=" * 60)

# Get current directory
current_dir = Path.cwd()
print(f"Current directory: {current_dir}")

# Check project structure
expected_dirs = [
    "data",
    "src", 
    "scripts",
    "notebooks",
    "models"
]

print("\nChecking project structure:")
for dir_name in expected_dirs:
    dir_path = current_dir / dir_name
    exists = "✓" if dir_path.exists() else "✗"
    print(f"  {exists} {dir_name}/")

# Check data structure
print("\nChecking data structure:")
data_path = current_dir / "data"
if data_path.exists():
    subdirs = ["raw", "processed", "splits"]
    for subdir in subdirs:
        subdir_path = data_path / subdir
        exists = "✓" if subdir_path.exists() else "✗"
        print(f"  {exists} data/{subdir}/")
        
        # Check RAVDESS specifically
        if subdir == "raw":
            ravdess_path = subdir_path / "RAVDESS"
            if ravdess_path.exists():
                print(f"    ✓ RAVDESS/ folder exists")
                # List contents
                try:
                    items = list(ravdess_path.iterdir())
                    print(f"    Found {len(items)} items:")
                    for item in items[:5]:  # Show first 5
                        item_type = "DIR" if item.is_dir() else "FILE"
                        print(f"      [{item_type}] {item.name}")
                    if len(items) > 5:
                        print(f"      ... and {len(items)-5} more")
                except Exception as e:
                    print(f"    Could not list contents: {e}")
            else:
                print(f"    ✗ RAVDESS/ folder NOT found")
                print(f"    Expected: {ravdess_path}")
else:
    print("  ✗ data/ folder not found!")

# Check Python path
print("\nPython information:")
print(f"  Python executable: {sys.executable}")
print(f"  Python version: {sys.version}")

# Check imports
print("\nTesting imports:")
try:
    import pandas
    print("  ✓ pandas")
except ImportError:
    print("  ✗ pandas NOT installed")

try:
    import numpy
    print("  ✓ numpy")
except ImportError:
    print("  ✗ numpy NOT installed")

# Create a simple test script in correct location
print("\n" + "=" * 60)
print("CREATING TEST SCRIPT")
print("=" * 60)

# Create test script in scripts folder
scripts_dir = current_dir / "scripts"
scripts_dir.mkdir(exist_ok=True)

test_script = scripts_dir / "test_imports.py"
test_content = '''#!/usr/bin/env python3
"""
Test script to verify imports and paths
"""

import sys
import os
from pathlib import Path

print("Test Script Running")
print(f"Working directory: {os.getcwd()}")
print(f"Python path: {sys.executable}")

# Try imports
try:
    import pandas as pd
    print(f"✓ pandas {pd.__version__}")
    
    # Test creating DataFrame
    df = pd.DataFrame({'test': [1, 2, 3]})
    print(f"✓ DataFrame created: {df.shape}")
    
except Exception as e:
    print(f"✗ Error: {e}")
'''

with open(test_script, 'w') as f:
    f.write(test_content)

print(f"Created: {test_script}")
print("\nTo test, run: python scripts/test_imports.py")

print("\n" + "=" * 60)
print("NEXT STEPS")
print("=" * 60)
print("1. Run: python scripts/test_imports.py")
print("2. Check if RAVDESS dataset is in data/raw/RAVDESS/")
print("3. If not, download and extract it there")
print("4. Then run: python scripts/extract_metadata.py")