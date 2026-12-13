#!/usr/bin/env python3
"""
Script to run training on combined RAVDESS + CREMA-D dataset
"""

import os
import sys
import yaml
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.training.combined_trainer import CombinedTrainer

def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description='Train on combined RAVDESS + CREMA-D dataset')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--test-small', action='store_true',
                       help='Test with small subset for quick verification')
    
    args = parser.parse_args()
    
    # Load configuration
    if not os.path.exists(args.config):
        print(f"Config file not found: {args.config}")
        print("Using default test config...")
        config = {
            'data': {
                'ravdess': {'path': 'data/raw/RAVDESS'},
                'cremad': {'path': 'data/raw/CREMA-D'}
            },
            'model': {
                'type': 'lstm',
                'hidden_dim': 64,
                'num_layers': 1,
                'dropout': 0.3
            },
            'training': {
                'n_folds': 2,
                'test_size': 0.3,
                'batch_size': 8,
                'epochs': 5,
                'learning_rate': 0.001,
                'weight_decay': 1e-5,
                'patience': 3,
                'test_mode': args.test_small  # Enable test mode if flag is set
            }
        }
    else:
        config = load_config(args.config)
        # Enable test mode if flag is set
        if args.test_small:
            config['training']['test_mode'] = True
            config['training']['n_folds'] = 2
            config['training']['epochs'] = 5
            config['training']['batch_size'] = 8
    
    print("Starting combined dataset training...")
    print(f"Configuration: {args.config}")
    print(f"Test mode: {'ON' if config['training'].get('test_mode', False) else 'OFF'}")
    
    try:
        # Create trainer and run
        trainer = CombinedTrainer(config)
        results = trainer.run()
        
        print("\nTraining completed successfully!")
        if results:
            print(f"Average Test Accuracy: {results['avg_test_accuracy']:.4f}")
        
    except Exception as e:
        print(f"\nError during training: {e}")
        print("\nTroubleshooting steps:")
        print("1. Check if datasets are correctly placed:")
        print("   - RAVDESS: data/raw/RAVDESS/Audio_Speech_Actors_01-24/")
        print("   - CREMA-D: data/raw/CREMA-D/AudioWAV/")
        print("2. Check if audio files are accessible")
        print("3. Try running with --test-small flag first")
        
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()