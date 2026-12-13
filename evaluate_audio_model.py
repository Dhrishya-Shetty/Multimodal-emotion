#!/usr/bin/env python3
"""
Evaluate audio-only model and generate confusion matrix
"""

import os
import torch
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import json

def load_model_and_data():
    """Load the trained model and test data"""
    
    # Load the checkpoint
    checkpoint = torch.load('models/best_model_tess.pth', map_location='cpu', weights_only=False)
    
    # Import your model class
    from run_tess_combined import EmotionNet, TESSRAVDESSDataset
    
    # Recreate model
    model = EmotionNet(
        input_dim=checkpoint['config']['input_dim'],
        num_classes=checkpoint['config']['num_classes'],
        dropout=0.0  # No dropout for evaluation
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load label encoder
    label_encoder = joblib.load('models/label_encoder_tess.pkl')
    
    # Load test data (you need to have saved it or recreate it)
    # For now, we'll recreate it
    from run_tess_combined import create_combined_dataset
    from sklearn.model_selection import train_test_split
    
    print("Loading dataset...")
    all_files, all_emotions = create_combined_dataset()
    
    # Split data
    _, X_temp, _, y_temp = train_test_split(
        all_files, all_emotions, test_size=0.3, random_state=42, stratify=all_emotions
    )
    _, X_test, _, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    # Create test dataset
    test_dataset = TESSRAVDESSDataset(X_test, y_test, seq_len=100, feature_dim=13, augment=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    return model, test_loader, test_dataset.label_encoder.classes_

def plot_confusion_matrix(y_true, y_pred, class_names, save_dir='evaluation/plots'):
    """Generate and save confusion matrix plots"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # 1. Basic confusion matrix with counts
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Audio-Only Emotion Recognition\nConfusion Matrix (Counts)', fontsize=14, pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix_counts.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Normalized confusion matrix (percentages)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='RdYlGn',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Audio-Only Emotion Recognition\nNormalized Confusion Matrix', fontsize=14, pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix_normalized.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Combined confusion matrix with both counts and percentages
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create heatmap
    im = ax.imshow(cm_normalized, cmap='viridis', aspect='auto', vmin=0, vmax=1)
    
    # Set labels
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    
    # Add colorbar
    plt.colorbar(im, ax=ax, label='Normalized Value')
    
    # Add text annotations with both count and percentage
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            count = cm[i, j]
            percent = cm_normalized[i, j]
            text = ax.text(j, i, f'{count}\n({percent:.1%})',
                          ha="center", va="center", 
                          color="white" if percent > 0.5 else "black",
                          fontsize=9)
    
    ax.set_title('Audio-Only Emotion Recognition\nConfusion Matrix with Counts and Percentages', 
                fontsize=14, pad=20)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix_detailed.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Error analysis heatmap (shows only misclassifications)
    cm_error = cm.copy()
    np.fill_diagonal(cm_error, 0)  # Set correct predictions to 0
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_error, annot=True, fmt='d', cmap='Reds',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Audio-Only Emotion Recognition\nMisclassification Analysis', fontsize=14, pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix_errors.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Confusion matrix plots saved to {save_dir}/")
    
    return cm, cm_normalized

def main():
    """Main evaluation function"""
    
    print("="*70)
    print("AUDIO-ONLY MODEL EVALUATION")
    print("="*70)
    
    # Load model and data
    print("\n📁 Loading model and test data...")
    model, test_loader, class_names = load_model_and_data()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Make predictions
    print("\n🔮 Making predictions...")
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    
    # Calculate metrics
    print("\n📊 Calculating metrics...")
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"\n📈 OVERALL PERFORMANCE:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    
    # Generate confusion matrix
    print("\n📊 Generating confusion matrix...")
    cm, cm_normalized = plot_confusion_matrix(y_true, y_pred, class_names)
    
    # Print classification report
    print("\n📋 CLASSIFICATION REPORT:")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Print confusion matrix as text
    print("\n📋 CONFUSION MATRIX (Counts):")
    print("="*60)
    
    # Print header
    print(f"{'':<12}", end="")
    for name in class_names:
        print(f"{name:<10}", end="")
    print("\n" + "-"*60)
    
    # Print rows
    for i, true_name in enumerate(class_names):
        print(f"{true_name:<12}", end="")
        for j in range(len(class_names)):
            print(f"{cm[i, j]:<10}", end="")
        print()
    
    # Save predictions
    np.save('evaluation/results/y_true.npy', y_true)
    np.save('evaluation/results/y_pred.npy', y_pred)
    
    # Save all metrics
    results = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_normalized': cm_normalized.tolist(),
        'class_names': class_names.tolist(),
        'total_samples': len(y_true),
        'correct_predictions': int(np.sum(y_true == y_pred)),
        'incorrect_predictions': int(np.sum(y_true != y_pred))
    }
    
    os.makedirs('evaluation/results', exist_ok=True)
    with open('evaluation/results/audio_evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("\n" + "="*70)
    print("✅ EVALUATION COMPLETE!")
    print("="*70)
    print("\n📁 Saved files:")
    print("  • evaluation/results/audio_evaluation_results.json")
    print("  • evaluation/plots/confusion_matrix_counts.png")
    print("  • evaluation/plots/confusion_matrix_normalized.png")
    print("  • evaluation/plots/confusion_matrix_detailed.png")
    print("  • evaluation/plots/confusion_matrix_errors.png")
    print("  • evaluation/results/y_true.npy")
    print("  • evaluation/results/y_pred.npy")

if __name__ == "__main__":
    main()