import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from tqdm import tqdm
import json
import warnings
warnings.filterwarnings('ignore')

# Import your data processor
try:
    from src.data.combined_processor import CombinedDataProcessor
except ImportError:
    # Try relative import
    import sys
    sys.path.append('.')
    from src.data.combined_processor import CombinedDataProcessor

class AudioEmotionDataset(Dataset):
    """PyTorch Dataset for audio emotion recognition"""
    
    def __init__(self, df, feature_col='features', label_col='label'):
        self.df = df.reset_index(drop=True)
        self.feature_col = feature_col
        self.label_col = label_col
        
        # Convert features to numpy array
        if feature_col in self.df.columns:
            self.features = np.array(self.df[feature_col].tolist())
            self.labels = np.array(self.df[label_col].tolist())
        else:
            # If features not extracted, extract them
            print("Features not found, extracting...")
            from src.data.combined_processor import CombinedDataProcessor
            processor = CombinedDataProcessor({'ravdess': {'path': ''}, 'cremad': {'path': ''}})
            self.df[feature_col] = self.df['audio'].apply(
                lambda x: processor.extract_audio_features(x)
            )
            self.features = np.array(self.df[feature_col].tolist())
            self.labels = np.array(self.df[label_col].tolist())
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        feature = self.features[idx].astype(np.float32)
        label = self.labels[idx]
        
        # Convert to torch tensors
        feature_tensor = torch.from_numpy(feature).float()
        label_tensor = torch.tensor(label).long()
        
        return feature_tensor, label_tensor

class LSTMModel(nn.Module):
    """Simple LSTM model for audio emotion recognition"""
    
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes, dropout=0.3):
        super(LSTMModel, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Bidirectional LSTM outputs 2 * hidden_dim
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        
        # LSTM layer
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use last hidden state
        if self.lstm.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]
        
        # Fully connected layers
        out = self.dropout(hidden)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out

class CombinedTrainer:
    def __init__(self, config):
        """
        Initialize trainer for combined dataset
        
        Args:
            config (dict): Configuration dictionary
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize data processor
        self.processor = CombinedDataProcessor(config['data'])
        
        # Label encoder will be created during data processing
        self.label_encoder = None
        
        # Create output directories
        os.makedirs('evaluation/results', exist_ok=True)
        os.makedirs('evaluation/plots', exist_ok=True)
        os.makedirs('models', exist_ok=True)
        
    def prepare_data_loaders(self):
        """Prepare data loaders for training"""
        
        print("Loading and processing combined dataset...")
        
        # Load and process datasets
        # Start with small subset for testing
        test_mode = self.config['training'].get('test_mode', False)
        
        if test_mode:
            print("Running in test mode with small subset...")
            # We'll create a small synthetic dataset for testing
            combined_df = self.create_test_data()
        else:
            # Load real data
            combined_df = self.processor.load_and_process_datasets(extract_features=True)
        
        # Get the label encoder from processor
        self.label_encoder = self.processor.label_encoder
        
        # Save label encoder
        joblib.dump(self.label_encoder, 'models/label_encoder.pkl')
        print(f"Label encoder saved with {len(self.label_encoder.classes_)} classes")
        print(f"Classes: {self.label_encoder.classes_}")
        
        # Create data splits
        splits = self.processor.create_data_splits(
            combined_df, 
            n_splits=min(self.config['training']['n_folds'], 3),  # Max 3 folds for testing
            test_size=self.config['training']['test_size']
        )
        
        # Save splits
        self.processor.save_splits(splits)
        
        # Prepare data loaders for each fold
        data_loaders = []
        
        for split in splits:
            # Create datasets
            train_dataset = AudioEmotionDataset(split['train'])
            val_dataset = AudioEmotionDataset(split['val'])
            test_dataset = AudioEmotionDataset(split['test'])
            
            # Create data loaders
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.config['training']['batch_size'],
                shuffle=True,
                num_workers=0  # 0 for Windows
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config['training']['batch_size'],
                shuffle=False,
                num_workers=0
            )
            
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.config['training']['batch_size'],
                shuffle=False,
                num_workers=0
            )
            
            data_loaders.append({
                'fold': split['fold'],
                'train': train_loader,
                'val': val_loader,
                'test': test_loader,
                'train_df': split['train'],
                'val_df': split['val'],
                'test_df': split['test']
            })
            
            print(f"Fold {split['fold']}: Train={len(split['train'])}, Val={len(split['val'])}, Test={len(split['test'])}")
        
        return data_loaders
    
    def create_test_data(self):
        """Create synthetic test data for debugging"""
        print("Creating synthetic test data...")
        
        # Create small synthetic dataset
        np.random.seed(42)
        n_samples = 100
        seq_len = 100
        n_features = 39
        n_classes = 6
        
        # Create synthetic features
        features = []
        labels = []
        
        for i in range(n_samples):
            # Create random features
            feat = np.random.randn(seq_len, n_features).astype(np.float32)
            features.append(feat)
            labels.append(i % n_classes)
        
        # Create dataframe
        df = pd.DataFrame({
            'features': features,
            'label': labels,
            'audio': [np.zeros(48000) for _ in range(n_samples)],  # 3s at 16kHz
            'emotion_std': ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad'] * (n_samples // 6),
            'dataset': ['ravdess'] * (n_samples // 2) + ['cremad'] * (n_samples // 2)
        })
        
        return df
    
    def initialize_model(self, input_dim, num_classes):
        """Initialize model based on configuration"""
        
        model_type = self.config['model']['type']
        
        if model_type == 'lstm':
            model = LSTMModel(
                input_dim=input_dim,
                hidden_dim=self.config['model']['hidden_dim'],
                num_layers=self.config['model']['num_layers'],
                num_classes=num_classes,
                dropout=self.config['model'].get('dropout', 0.3)
            )
        else:
            # Default to LSTM
            model = LSTMModel(
                input_dim=input_dim,
                hidden_dim=64,
                num_layers=1,
                num_classes=num_classes,
                dropout=0.3
            )
        
        print(f"Created {model_type.upper()} model with {sum(p.numel() for p in model.parameters()):,} parameters")
        return model.to(self.device)
    
    def train_epoch(self, model, train_loader, criterion, optimizer):
        """Train for one epoch"""
        model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        for batch_idx, (data, labels) in enumerate(train_loader):
            data, labels = data.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Get predictions
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0
        
        return avg_loss, accuracy
    
    def validate_epoch(self, model, val_loader, criterion):
        """Validate for one epoch"""
        model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, labels in val_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                
                outputs = model(data)
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                
                # Get predictions
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0
        accuracy = accuracy_score(all_labels, all_preds) if len(all_labels) > 0 else 0
        f1 = f1_score(all_labels, all_preds, average='weighted') if len(all_labels) > 0 else 0
        
        return avg_loss, accuracy, f1, all_preds, all_labels
    
    def train_fold(self, fold_idx, train_loader, val_loader, test_loader):
        """Train model for one fold"""
        
        print(f"\n{'='*50}")
        print(f"Training Fold {fold_idx + 1}")
        print(f"{'='*50}")
        
        # Get input dimensions from first batch
        sample_batch, _ = next(iter(train_loader))
        input_dim = sample_batch.shape[2]
        num_classes = len(self.label_encoder.classes_)
        
        # Initialize model
        model = self.initialize_model(input_dim, num_classes)
        
        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training'].get('weight_decay', 1e-5)
        )
        
        # Training history
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': []
        }
        
        best_val_acc = 0
        best_model_state = None
        patience_counter = 0
        patience = self.config['training'].get('patience', 10)
        
        # Training loop
        epochs = self.config['training']['epochs']
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch(model, train_loader, criterion, optimizer)
            
            # Validate
            val_loss, val_acc, val_f1, _, _ = self.validate_epoch(model, val_loader, criterion)
            
            # Save history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['val_f1'].append(val_f1)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict().copy()
                patience_counter = 0
                
                # Save model
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': best_model_state,
                    'val_acc': best_val_acc,
                    'config': self.config
                }, f'models/best_model_fold_{fold_idx}.pt')
                
                print(f"✓ Saved best model with validation accuracy: {best_val_acc:.4f}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break
        
        # Load best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        # Test on test set
        print("\nTesting on test set...")
        test_loss, test_acc, test_f1, test_preds, test_labels = self.validate_epoch(
            model, test_loader, criterion
        )
        
        print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}, Test F1: {test_f1:.4f}")
        
        # Save results
        results = {
            'fold': fold_idx,
            'best_val_acc': best_val_acc,
            'test_acc': test_acc,
            'test_f1': test_f1,
            'history': history,
            'test_predictions': test_preds,
            'test_labels': test_labels
        }
        
        return results
    
    def evaluate_results(self, all_results):
        """Evaluate and save all results"""
        
        print(f"\n{'='*50}")
        print("Overall Evaluation Results")
        print(f"{'='*50}")
        
        if not all_results:
            print("No results to evaluate")
            return None
        
        # Calculate average metrics
        test_accuracies = [r['test_acc'] for r in all_results]
        test_f1_scores = [r['test_f1'] for r in all_results]
        
        avg_test_acc = np.mean(test_accuracies)
        std_test_acc = np.std(test_accuracies)
        avg_test_f1 = np.mean(test_f1_scores)
        std_test_f1 = np.std(test_f1_scores)
        
        print(f"Average Test Accuracy: {avg_test_acc:.4f} ± {std_test_acc:.4f}")
        print(f"Average Test F1-Score: {avg_test_f1:.4f} ± {std_test_f1:.4f}")
        
        # Save overall results
        overall_results = {
            'avg_test_accuracy': float(avg_test_acc),
            'std_test_accuracy': float(std_test_acc),
            'avg_test_f1': float(avg_test_f1),
            'std_test_f1': float(std_test_f1),
            'fold_results': [
                {
                    'fold': r['fold'],
                    'test_accuracy': float(r['test_acc']),
                    'test_f1': float(r['test_f1'])
                }
                for r in all_results
            ]
        }
        
        # Save to JSON
        with open('evaluation/results/overall_results.json', 'w') as f:
            json.dump(overall_results, f, indent=4)
        
        # Create confusion matrix for the last fold if we have labels
        if all_results[-1]['test_labels']:
            try:
                cm = confusion_matrix(
                    all_results[-1]['test_labels'],
                    all_results[-1]['test_predictions']
                )
                
                # Plot confusion matrix
                plt.figure(figsize=(10, 8))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                           xticklabels=self.label_encoder.classes_,
                           yticklabels=self.label_encoder.classes_)
                plt.title(f'Confusion Matrix (Fold {all_results[-1]["fold"]})')
                plt.ylabel('True Label')
                plt.xlabel('Predicted Label')
                plt.tight_layout()
                plt.savefig('evaluation/plots/confusion_matrix.png', dpi=300)
                plt.close()
                print("✓ Confusion matrix saved")
            except:
                print("Could not create confusion matrix")
        
        return overall_results
    
    def run(self):
        """Main training loop"""
        
        print("Starting combined dataset training...")
        
        # Prepare data loaders
        data_loaders = self.prepare_data_loaders()
        
        all_results = []
        
        # Train each fold
        for fold_data in data_loaders:
            fold_idx = fold_data['fold']
            train_loader = fold_data['train']
            val_loader = fold_data['val']
            test_loader = fold_data['test']
            
            # Train this fold
            results = self.train_fold(fold_idx, train_loader, val_loader, test_loader)
            all_results.append(results)
        
        # Evaluate all results
        overall_results = self.evaluate_results(all_results)
        
        print("\nTraining completed!")
        if overall_results:
            print(f"Final Results: Test Accuracy = {overall_results['avg_test_accuracy']:.4f} ± {overall_results['std_test_accuracy']:.4f}")
        
        return overall_results

def main():
    """Main function to run training"""
    
    # Simple configuration for testing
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
            'test_mode': True  # Start with test mode
        }
    }
    
    # Create trainer and run
    trainer = CombinedTrainer(config)
    results = trainer.run()
    
    if results:
        print("\nResults saved to:")
        print("- evaluation/results/overall_results.json")
        print("- evaluation/plots/confusion_matrix.png")
        print("- models/best_model_fold_*.pt")

if __name__ == "__main__":
    main()