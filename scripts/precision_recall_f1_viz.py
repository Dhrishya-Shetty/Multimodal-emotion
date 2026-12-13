"""
Precision, Recall, F1-Score Bar Charts for Each Emotion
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

print("="*60)
print("GENERATING PRECISION/RECALL/F1 CHARTS")
print("="*60)

# Your actual results from validation
emotions = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fear', 'Disgust']

precision = [83.3, 86.4, 83.7, 81.4, 88.1, 87.2, 100.0]
recall = [83.3, 90.5, 85.7, 83.3, 88.1, 81.0, 97.6]
f1_score = [83.3, 88.4, 84.7, 82.4, 88.1, 84.0, 98.8]

# ============================================
# FIGURE 1: Grouped Bar Chart (All Metrics)
# ============================================

print("\n1. Generating Grouped Bar Chart...")

fig1, ax1 = plt.subplots(figsize=(14, 7))

x = np.arange(len(emotions))
width = 0.25

bars1 = ax1.bar(x - width, precision, width, label='Precision', color='#3498DB', edgecolor='black')
bars2 = ax1.bar(x, recall, width, label='Recall', color='#2ECC71', edgecolor='black')
bars3 = ax1.bar(x + width, f1_score, width, label='F1-Score', color='#E74C3C', edgecolor='black')

ax1.set_xlabel('Emotion', fontsize=13, fontweight='bold')
ax1.set_ylabel('Score (%)', fontsize=13, fontweight='bold')
ax1.set_title('Precision, Recall, and F1-Score by Emotion Class', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(emotions, rotation=45, ha='right')
ax1.set_ylim([70, 105])
ax1.legend(loc='upper right', fontsize=11)
ax1.grid(True, alpha=0.3, axis='y')

# Add value labels on precision bars
for bar, val in zip(bars1, precision):
    ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
             f'{val:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('evaluation/results/Precision_Recall_F1_Grouped.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Precision_Recall_F1_Grouped.png")

# ============================================
# FIGURE 2: Heatmap of Metrics
# ============================================

print("\n2. Generating Metrics Heatmap...")

fig2, ax2 = plt.subplots(figsize=(10, 6))

metrics_data = np.array([precision, recall, f1_score])
metric_labels = ['Precision', 'Recall', 'F1-Score']

im = ax2.imshow(metrics_data, cmap='RdYlGn', vmin=70, vmax=100, aspect='auto')

ax2.set_xticks(np.arange(len(emotions)))
ax2.set_yticks(np.arange(len(metric_labels)))
ax2.set_xticklabels(emotions, rotation=45, ha='right', fontsize=10)
ax2.set_yticklabels(metric_labels, fontsize=11)
ax2.set_xlabel('Emotion', fontsize=12, fontweight='bold')
ax2.set_ylabel('Metric', fontsize=12, fontweight='bold')
ax2.set_title('Performance Metrics Heatmap', fontsize=14, fontweight='bold')

# Add text annotations
for i in range(len(metric_labels)):
    for j in range(len(emotions)):
        text = ax2.text(j, i, f'{metrics_data[i, j]:.1f}%',
                       ha="center", va="center", color="black" if metrics_data[i, j] < 85 else "white", fontweight='bold')

plt.colorbar(im, ax=ax2, label='Score (%)')

plt.tight_layout()
plt.savefig('evaluation/results/Metrics_Heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Metrics_Heatmap.png")

# ============================================
# FIGURE 3: Radar Chart (For Thesis)
# ============================================

print("\n3. Generating Radar Chart...")

fig3, ax3 = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

angles = np.linspace(0, 2 * np.pi, len(emotions), endpoint=False).tolist()
angles += angles[:1]  # Close the loop

# Precision
precision_radar = precision + precision[:1]
ax3.plot(angles, precision_radar, 'o-', linewidth=2, label='Precision', color='#3498DB')
ax3.fill(angles, precision_radar, alpha=0.25, color='#3498DB')

# Recall
recall_radar = recall + recall[:1]
ax3.plot(angles, recall_radar, 'o-', linewidth=2, label='Recall', color='#2ECC71')
ax3.fill(angles, recall_radar, alpha=0.25, color='#2ECC71')

# F1-Score
f1_radar = f1_score + f1_score[:1]
ax3.plot(angles, f1_radar, 'o-', linewidth=2, label='F1-Score', color='#E74C3C')
ax3.fill(angles, f1_radar, alpha=0.25, color='#E74C3C')

ax3.set_xticks(angles[:-1])
ax3.set_xticklabels(emotions, fontsize=10)
ax3.set_ylim(70, 105)
ax3.set_title('Radar Chart of Performance Metrics by Emotion', fontsize=14, fontweight='bold', pad=20)
ax3.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

plt.tight_layout()
plt.savefig('evaluation/results/Metrics_Radar_Chart.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Metrics_Radar_Chart.png")

