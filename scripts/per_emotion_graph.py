"""
Per-Emotion Classification Performance Graph
Shows accuracy, precision, recall, F1-score for each emotion
"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os

os.makedirs('evaluation/results', exist_ok=True)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# ============================================
# YOUR ACTUAL RESULTS (from validation_confusion_matrix.py)
# ============================================

emotions = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fear', 'Disgust']

# Metrics from your validation results
accuracy = [83.3, 90.5, 85.7, 83.3, 88.1, 81.0, 97.6]
precision = [83.3, 86.4, 83.7, 81.4, 88.1, 87.2, 100.0]
recall = [83.3, 90.5, 85.7, 83.3, 88.1, 81.0, 97.6]
f1_score = [83.3, 88.4, 84.7, 82.4, 88.1, 84.0, 98.8]

# ============================================
# FIGURE 1: Grouped Bar Chart - All Metrics
# ============================================

fig1, ax1 = plt.subplots(figsize=(14, 7))

x = np.arange(len(emotions))
width = 0.2

bars1 = ax1.bar(x - 1.5*width, accuracy, width, label='Accuracy', color='#3498DB', edgecolor='black')
bars2 = ax1.bar(x - 0.5*width, precision, width, label='Precision', color='#2ECC71', edgecolor='black')
bars3 = ax1.bar(x + 0.5*width, recall, width, label='Recall', color='#E74C3C', edgecolor='black')
bars4 = ax1.bar(x + 1.5*width, f1_score, width, label='F1-Score', color='#F39C12', edgecolor='black')

ax1.set_xlabel('Emotion', fontsize=13, fontweight='bold')
ax1.set_ylabel('Score (%)', fontsize=13, fontweight='bold')
ax1.set_title('Per-Emotion Classification Performance\n(Validation Set - 72.9% Overall Accuracy)', 
              fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(emotions, rotation=45, ha='right')
ax1.set_ylim([0, 105])
ax1.legend(loc='upper right', fontsize=11)
ax1.grid(True, alpha=0.3, axis='y')

# Add value labels on bars (only accuracy for clarity)
for bar, acc in zip(bars1, accuracy):
    ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
             f'{acc:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('evaluation/results/Per_Emotion_Classification_Performance.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: evaluation/results/Per_Emotion_Classification_Performance.png")

# ============================================
# FIGURE 2: Accuracy Bar Chart with Color Coding
# ============================================

fig2, ax2 = plt.subplots(figsize=(12, 6))

# Color code based on performance
colors = ['#2ECC71' if acc >= 85 else '#F39C12' if acc >= 80 else '#E74C3C' for acc in accuracy]

bars = ax2.bar(emotions, accuracy, color=colors, edgecolor='black', linewidth=1.5)

# Add value labels
for bar, acc in zip(bars, accuracy):
    ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
             f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

ax2.set_xlabel('Emotion', fontsize=13, fontweight='bold')
ax2.set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold')
ax2.set_title('Per-Emotion Classification Accuracy', fontsize=14, fontweight='bold')
ax2.set_ylim([0, 105])
ax2.axhline(y=72.9, color='red', linestyle='--', linewidth=2, label=f'Overall Avg: 72.9%')
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3, axis='y')

plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('evaluation/results/Per_Emotion_Accuracy.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: evaluation/results/Per_Emotion_Accuracy.png")

# ============================================
# FIGURE 3: Horizontal Bar Chart (Better for Thesis)
# ============================================

fig3, ax3 = plt.subplots(figsize=(10, 7))

y_pos = np.arange(len(emotions))

# Sort by accuracy for better visualization
sorted_indices = np.argsort(accuracy)
sorted_emotions = [emotions[i] for i in sorted_indices]
sorted_accuracy = [accuracy[i] for i in sorted_indices]

colors_horiz = ['#2ECC71' if acc >= 85 else '#F39C12' if acc >= 80 else '#E74C3C' for acc in sorted_accuracy]

bars = ax3.barh(y_pos, sorted_accuracy, color=colors_horiz, edgecolor='black', lineheight=0.8)

ax3.set_yticks(y_pos)
ax3.set_yticklabels(sorted_emotions, fontsize=11)
ax3.set_xlabel('Accuracy (%)', fontsize=13, fontweight='bold')
ax3.set_title('Per-Emotion Classification Accuracy (Sorted)', fontsize=14, fontweight='bold')
ax3.set_xlim([0, 105])
ax3.axvline(x=72.9, color='red', linestyle='--', linewidth=2, label=f'Overall Avg: 72.9%')
ax3.legend(loc='lower right')
ax3.grid(True, alpha=0.3, axis='x')

# Add value labels
for bar, acc in zip(bars, sorted_accuracy):
    ax3.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
             f'{acc:.1f}%', ha='left', va='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('evaluation/results/Per_Emotion_Accuracy_Horizontal.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: evaluation/results/Per_Emotion_Accuracy_Horizontal.png")

print("\n✅ Per-emotion graphs generated successfully!")