# check_numpy.py
import sys
print(f"Python version: {sys.version}")
print(f"Python executable: {sys.executable}")

try:
    import numpy
    print(f"✓ NumPy is available")
    print(f"  Version: {numpy.__version__}")
    print(f"  Path: {numpy.__file__}")
except ImportError as e:
    print(f"✗ NumPy is NOT available: {e}")
    print("\nInstalling NumPy...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "numpy"])
    print("✓ NumPy installed!")