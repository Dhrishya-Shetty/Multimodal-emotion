"""
Launch Streamlit web demo
"""
import subprocess
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
streamlit_app = project_root / "src" / "demo" / "streamlit_app.py"

print("Launching Streamlit web demo...")
print(f"App: {streamlit_app}")

# Run streamlit
subprocess.run([sys.executable, "-m", "streamlit", "run", str(streamlit_app)])