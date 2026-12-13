#!/usr/bin/env python3
"""
Project Setup Script
Creates the complete folder structure for the multimodal emotion recognition project
"""

import os
import sys
from pathlib import Path

def create_structure(base_path):
    """Create the complete folder structure"""
    
    directories = [
        # Data directories
        "data/raw/RAVDESS",
        "data/processed/audio_features",
        "data/processed/visual_features",
        "data/processed/metadata",
        "data/splits",
        
        # Notebooks
        "notebooks",
        
        # Source code
        "src/data",
        "src/models",
        "src/training",
        "src/demo",
        
        # Experiments and models
        "experiments/baseline_audio",
        "experiments/baseline_visual",
        "experiments/transformer_fusion",
        "models",
        
        # Evaluation
        "evaluation/results/confusion_matrices",
        "evaluation/results/metrics",
        "evaluation/results/plots",
        "evaluation/reports",
        
        # Configs and scripts
        "configs",
        "scripts",
    ]
    
    # Create directories
    for directory in directories:
        dir_path = base_path / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created: {dir_path}")
        
        # Add __init__.py to Python packages
        if directory.startswith("src/"):
            init_file = dir_path / "__init__.py"
            init_file.touch(exist_ok=True)
    
    # Create empty README files
    readme_files = [
        "data/raw/RAVDESS/README.txt",
        "data/processed/README.txt",
        "notebooks/README.txt",
        "evaluation/README.txt",
    ]
    
    for readme in readme_files:
        readme_path = base_path / readme
        readme_path.parent.mkdir(parents=True, exist_ok=True)
        with open(readme_path, 'w') as f:
            f.write("# Placeholder\n")
    
    print("\nFolder structure created successfully!")

def create_requirements():
    """Create requirements.txt file"""
    
    requirements = """torch>=2.0.0
torchvision>=0.15.0
librosa>=0.10.0
opencv-python>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
tqdm>=4.65.0
facenet-pytorch>=2.5.0
moviepy>=1.0.3
streamlit>=1.28.0
pillow>=10.0.0
pyyaml>=6.0
tensorboard>=2.14.0
jupyter>=1.0.0
ipywidgets>=8.0.0
"""
    
    with open("requirements.txt", "w") as f:
        f.write(requirements)
    print("Created requirements.txt")

def create_gitignore():
    """Create .gitignore file"""
    
    gitignore = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Project
data/processed/
models/
experiments/
*.pth
*.pt

# Jupyter Notebook
.ipynb_checkpoints

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db
"""
    
    with open(".gitignore", "w") as f:
        f.write(gitignore)
    print("Created .gitignore")

def main():
    """Main setup function"""
    project_root = Path.cwd()
    
    print("=" * 60)
    print("Multimodal Emotion Recognition Project Setup")
    print("=" * 60)
    
    create_structure(project_root)
    create_requirements()
    create_gitignore()
    
    print("\n" + "=" * 60)
    print("SETUP COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Download RAVDESS dataset and place in data/raw/RAVDESS/")
    print("2. Install dependencies: pip install -r requirements.txt")
    print("3. Run preprocessing scripts")
    print("4. Start with notebooks/01_data_exploration.ipynb")

if __name__ == "__main__":
    main()
