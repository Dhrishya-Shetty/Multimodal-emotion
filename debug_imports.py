"""
Debug import issues
"""
import os
import sys
from pathlib import Path

print("Debugging imports...")
print(f"Current directory: {os.getcwd()}")
print(f"Python executable: {sys.executable}")

# Check src/data structure
project_root = Path.cwd()
src_data = project_root / "src" / "data"

print(f"\nChecking {src_data}:")
if src_data.exists():
    for item in src_data.iterdir():
        print(f"  {item.name}")
else:
    print("  ✗ src/data not found!")

# Try different import approaches
print("\nTrying imports:")

# Approach 1: Direct import
print("\n1. Direct import:")
try:
    import src.data.utils
    print("  ✓ Success!")
except ImportError as e:
    print(f"  ✗ Failed: {e}")

# Approach 2: Add to path
print("\n2. Add to path and import:")
sys.path.insert(0, str(project_root / "src"))
try:
    import data.utils
    print("  ✓ Success!")
    print(f"  Module location: {data.utils.__file__}")
except ImportError as e:
    print(f"  ✗ Failed: {e}")

# Approach 3: Import file directly
print("\n3. Import file directly:")
utils_path = project_root / "src" / "data" / "utils.py"
if utils_path.exists():
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("utils_module", utils_path)
        utils_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(utils_module)
        print("  ✓ Success!")
        
        # Check what's in the module
        print(f"  Contents: {[x for x in dir(utils_module) if not x.startswith('_')]}")
        
        # Check if RAVDESSMetadata exists
        if hasattr(utils_module, 'RAVDESSMetadata'):
            print("  ✓ Found RAVDESSMetadata class")
            # Check method signature
            if hasattr(utils_module.RAVDESSMetadata, 'parse_filename'):
                print("  ✓ Has parse_filename method")
                import inspect
                sig = inspect.signature(utils_module.RAVDESSMetadata.parse_filename)
                print(f"  Method signature: {sig}")
        else:
            print("  ✗ RAVDESSMetadata not found!")
            
    except Exception as e:
        print(f"  ✗ Failed: {e}")
else:
    print(f"  ✗ File not found: {utils_path}")

print("\n" + "=" * 60)
print("QUICK FIX:")
print("=" * 60)
print("If imports fail, update your utils.py with this fix:")

fix_code = '''
# Add this to the top of your src/data/utils.py:
import os
import sys
from pathlib import Path

# Add this __init__.py check
if __name__ == "__main__":
    # If running directly, add parent directories to path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
'''

print(fix_code)