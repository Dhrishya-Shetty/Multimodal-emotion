"""
Generate Figures 5.3 and 5.4: Facial Frame Extraction and Visual Preprocessing Pipeline
For thesis - Visual data processing illustrations
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path
import os

os.makedirs('evaluation/results', exist_ok=True)

# Set publication-quality style
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14

print("="*60)
print("GENERATING VISUAL PREPROCESSING FIGURES")
print("="*60)

# ============================================
# FIGURE 5.3: Facial Frame Extraction Process
# ============================================

print("\n1. Generating Figure 5.3: Facial Frame Extraction Process...")

fig3, axes = plt.subplots(2, 4, figsize=(16, 9))
fig3.suptitle('Figure 5.3: Facial Frame Extraction Process from Video', 
              fontsize=14, fontweight='bold', y=0.98)

# Create a sequence of frames showing face extraction
frames_sequence = []

# Generate synthetic face images at different stages
for i in range(8):
    ax = axes[i // 4, i % 4]
    
    # Create face image
    face_img = np.ones((200, 200, 3)) * 0.9
    
    # Draw face outline
    face_center = (100, 100)
    face_radius = 70
    
    # Draw face
    face_circle = Circle(face_center, face_radius, facecolor='#F5CBA7', 
                          edgecolor='black', linewidth=2)
    ax.add_patch(face_circle)
    
    # Draw eyes
    eye1 = Circle((70, 80), 12, facecolor='white', edgecolor='black', linewidth=1.5)
    eye2 = Circle((130, 80), 12, facecolor='white', edgecolor='black', linewidth=1.5)
    pupil1 = Circle((70, 80), 5, facecolor='black')
    pupil2 = Circle((130, 80), 5, facecolor='black')
    ax.add_patch(eye1)
    ax.add_patch(eye2)
    ax.add_patch(pupil1)
    ax.add_patch(pupil2)
    
    # Draw eyebrows
    eyebrow1 = plt.Line2D([55, 85], [60, 60], color='black', linewidth=3)
    eyebrow2 = plt.Line2D([115, 145], [60, 60], color='black', linewidth=3)
    ax.add_line(eyebrow1)
    ax.add_line(eyebrow2)
    
    # Different emotions for different frames
    if i % 3 == 0:  # Happy
        mouth = patches.Arc((100, 140), 50, 30, theta1=0, theta2=180, 
                            color='black', linewidth=2.5)
        emotion_text = "Happy"
    elif i % 3 == 1:  # Sad
        mouth = patches.Arc((100, 150), 50, 30, theta1=180, theta2=360, 
                            color='black', linewidth=2.5)
        emotion_text = "Sad"
    else:  # Neutral
        mouth = Rectangle((80, 135), 40, 4, color='black')
        emotion_text = "Neutral"
    
    ax.add_patch(mouth)
    
    # Add bounding box (face detection)
    bbox = Rectangle((30, 30), 140, 140, linewidth=3, edgecolor='red', 
                      facecolor='none', linestyle='--')
    ax.add_patch(bbox)
    
    # Add frame number and emotion
    ax.text(10, 190, f'Frame {i+1}', fontsize=10, fontweight='bold', color='blue')
    ax.text(150, 190, emotion_text, fontsize=9, fontweight='bold', 
            color='green', ha='right')
    
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 200)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    
    # Add arrows between frames (except last)
    if i < 7:
        ax.annotate('', xy=(200, 100), xytext=(210, 100),
                   arrowprops=dict(arrowstyle='->', color='gray', lw=2))

# Add overall caption
fig3.text(0.5, 0.02, 
          'Fig 5.3: Sequential frame extraction from video with face detection bounding boxes. '
          'Each frame undergoes face detection (red dashed box) and is labeled with '
          'the corresponding emotion expression.',
          ha='center', fontsize=10, style='italic')

plt.tight_layout()
plt.savefig('evaluation/results/Figure_5.3_Facial_Frame_Extraction.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Figure_5.3_Facial_Frame_Extraction.png")

# ============================================
# FIGURE 5.4: Visual Preprocessing Pipeline
# ============================================

print("\n2. Generating Figure 5.4: Visual Preprocessing Pipeline...")

fig4, ax4 = plt.subplots(figsize=(16, 8))
ax4.set_xlim(0, 16)
ax4.set_ylim(0, 8)
ax4.axis('off')

# Define colors
colors = {
    'input': '#3498DB',      # Blue
    'detection': '#E74C3C',   # Red
    'crop': '#2ECC71',        # Green
    'resize': '#F39C12',      # Orange
    'normalize': '#9B59B6',   # Purple
    'output': '#1ABC9C'       # Teal
}

# ============================================
# Step 1: Input Video
# ============================================

# Video icon
video_box = FancyBboxPatch((0.5, 3.5), 2, 2, boxstyle="round,pad=0.1",
                            facecolor=colors['input'], edgecolor='black', linewidth=2, alpha=0.7)
ax4.add_patch(video_box)
ax4.text(1.5, 5, 'RAW VIDEO\nINPUT', ha='center', va='center', fontsize=10, fontweight='bold')
ax4.text(1.5, 4.2, '(MP4/FLV)', ha='center', va='center', fontsize=8)

# Arrow
ax4.annotate('', xy=(3, 4.5), xytext=(2.5, 4.5), 
            arrowprops=dict(arrowstyle='->', color='black', lw=2))

# ============================================
# Step 2: Frame Extraction
# ============================================

frame_box = FancyBboxPatch((3.2, 3.5), 2, 2, boxstyle="round,pad=0.1",
                            facecolor=colors['detection'], edgecolor='black', linewidth=2, alpha=0.5)
ax4.add_patch(frame_box)
ax4.text(4.2, 5, 'FRAME\nEXTRACTION', ha='center', va='center', fontsize=10, fontweight='bold')
ax4.text(4.2, 4.2, '(25 fps → 75 frames)', ha='center', va='center', fontsize=7)

# Arrow
ax4.annotate('', xy=(5.7, 4.5), xytext=(5.2, 4.5), 
            arrowprops=dict(arrowstyle='->', color='black', lw=2))

# ============================================
# Step 3: Face Detection (MTCNN)
# ============================================

detection_box = FancyBboxPatch((5.9, 3.5), 2.2, 2, boxstyle="round,pad=0.1",
                                facecolor=colors['crop'], edgecolor='black', linewidth=2, alpha=0.5)
ax4.add_patch(detection_box)
ax4.text(7, 5, 'FACE\nDETECTION', ha='center', va='center', fontsize=10, fontweight='bold')
ax4.text(7, 4.2, '(MTCNN)', ha='center', va='center', fontsize=8)

# Arrow
ax4.annotate('', xy=(8.5, 4.5), xytext=(8.1, 4.5), 
            arrowprops=dict(arrowstyle='->', color='black', lw=2))

# ============================================
# Step 4: Face Cropping & Resizing
# ============================================

crop_box = FancyBboxPatch((8.7, 3.5), 2, 2, boxstyle="round,pad=0.1",
                           facecolor=colors['resize'], edgecolor='black', linewidth=2, alpha=0.5)
ax4.add_patch(crop_box)
ax4.text(9.7, 5, 'CROP &\nRESIZE', ha='center', va='center', fontsize=10, fontweight='bold')
ax4.text(9.7, 4.2, '(112×112)', ha='center', va='center', fontsize=8)

# Arrow
ax4.annotate('', xy=(11.2, 4.5), xytext=(10.7, 4.5), 
            arrowprops=dict(arrowstyle='->', color='black', lw=2))

# ============================================
# Step 5: Normalization
# ============================================

norm_box = FancyBboxPatch((11.4, 3.5), 2, 2, boxstyle="round,pad=0.1",
                           facecolor=colors['normalize'], edgecolor='black', linewidth=2, alpha=0.5)
ax4.add_patch(norm_box)
ax4.text(12.4, 5, 'NORMALIZATION', ha='center', va='center', fontsize=9, fontweight='bold')
ax4.text(12.4, 4.2, '(ImageNet stats)', ha='center', va='center', fontsize=7)

# Arrow
ax4.annotate('', xy=(13.9, 4.5), xytext=(13.4, 4.5), 
            arrowprops=dict(arrowstyle='->', color='black', lw=2))

# ============================================
# Step 6: Output Tensor
# ============================================

output_box = FancyBboxPatch((14.1, 3.5), 1.8, 2, boxstyle="round,pad=0.1",
                             facecolor=colors['output'], edgecolor='black', linewidth=2, alpha=0.7)
ax4.add_patch(output_box)
ax4.text(15, 5, 'OUTPUT\nTENSOR', ha='center', va='center', fontsize=9, fontweight='bold')
ax4.text(15, 4.2, '[8,3,112,112]', ha='center', va='center', fontsize=7)

# ============================================
# Add detailed sub-steps below each main step
# ============================================

# Sub-step descriptions
sub_steps = [
    ("• 25 fps capture\n• 3-second clips", 3.2, 2.5),
    ("• Total 75 frames\n• Temporal sampling", 5.2, 2.5),
    ("• MTCNN algorithm\n• 99% detection rate", 7.8, 2.5),
    ("• Face alignment\n• ROI extraction", 9.7, 2.5),
    ("• Zero-mean\n• Unit variance", 12.4, 2.5),
    ("• CNN input\n• Batch ready", 15, 2.5)
]

for text, x, y in sub_steps:
    ax4.text(x, y, text, ha='center', va='center', fontsize=7, alpha=0.7, style='italic')

# ============================================
# Add visual representations (icons/mini-images)
# ============================================

# Video icon (film strip)
ax4.add_patch(Rectangle((1, 6.5), 0.3, 0.8, facecolor='black'))
ax4.add_patch(Rectangle((1.5, 6.5), 0.3, 0.8, facecolor='black'))
ax4.add_patch(Rectangle((1, 7.5), 0.3, 0.8, facecolor='black'))
ax4.add_patch(Rectangle((1.5, 7.5), 0.3, 0.8, facecolor='black'))
ax4.text(2.5, 7.2, 'Video\nFrames', ha='center', va='center', fontsize=7)

# Face icon (simple face)
face_circle_small = Circle((4.2, 7.2), 0.4, facecolor='#F5CBA7', edgecolor='black', linewidth=1)
ax4.add_patch(face_circle_small)
ax4.text(4.2, 7.2, '😊', ha='center', va='center', fontsize=10)

# Cropped face icon
crop_circle = Circle((9.7, 7.2), 0.4, facecolor='#F5CBA7', edgecolor='black', linewidth=1)
ax4.add_patch(crop_circle)
ax4.text(9.7, 7.2, '😊', ha='center', va='center', fontsize=10)

# Tensor icon
tensor_box_small = Rectangle((14.4, 6.6), 0.8, 0.8, facecolor=colors['output'], alpha=0.5, edgecolor='black')
ax4.add_patch(tensor_box_small)
ax4.text(14.8, 7, 'Tensor', ha='center', va='center', fontsize=6, fontweight='bold')

# ============================================
# Title and caption
# ============================================

ax4.set_title('Figure 5.4: Visual Preprocessing Pipeline for Facial Emotion Recognition', 
              fontsize=14, fontweight='bold', pad=20)

fig4.text(0.5, 0.02, 
          'Fig 5.4: Complete visual preprocessing pipeline. Raw video input undergoes frame extraction, '
          'face detection via MTCNN, cropping/alignment, resizing to 112×112, and normalization. '
          'Final output is a tensor of shape [8, 3, 112, 112] ready for CNN input.',
          ha='center', fontsize=10, style='italic')

plt.tight_layout()
plt.savefig('evaluation/results/Figure_5.4_Visual_Preprocessing_Pipeline.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Figure_5.4_Visual_Preprocessing_Pipeline.png")

# ============================================
# BONUS: Detailed Face Detection Visualization
# ============================================

print("\n3. Generating Bonus: Detailed Face Detection Steps...")

fig_bonus, axes_bonus = plt.subplots(1, 3, figsize=(15, 5))
fig_bonus.suptitle('Face Detection and Alignment Process (MTCNN)', 
                   fontsize=14, fontweight='bold')

# Step 1: Original frame with detection
ax1 = axes_bonus[0]
# Create a scene with multiple face candidates
face_img = np.ones((224, 224, 3)) * 0.9
# Draw face
face_circle = Circle((112, 112), 60, facecolor='#F5CBA7', edgecolor='black', linewidth=2)
ax1.add_patch(face_circle)
# Draw features
eye1 = Circle((90, 90), 8, facecolor='white', edgecolor='black')
eye2 = Circle((134, 90), 8, facecolor='white', edgecolor='black')
pupil1 = Circle((90, 90), 3, facecolor='black')
pupil2 = Circle((134, 90), 3, facecolor='black')
ax1.add_patch(eye1)
ax1.add_patch(eye2)
ax1.add_patch(pupil1)
ax1.add_patch(pupil2)
# Bounding box
bbox = Rectangle((55, 55), 114, 114, linewidth=3, edgecolor='red', facecolor='none', linestyle='--')
ax1.add_patch(bbox)
ax1.text(10, 210, 'Face Detection Box', fontsize=9, color='red', fontweight='bold')
ax1.set_xlim(0, 224)
ax1.set_ylim(0, 224)
ax1.set_xticks([])
ax1.set_yticks([])
ax1.set_title('1. Face Detection', fontsize=11, fontweight='bold')

# Step 2: Cropped face
ax2 = axes_bonus[1]
# Zoomed face
face_circle2 = Circle((56, 56), 45, facecolor='#F5CBA7', edgecolor='black', linewidth=2)
ax2.add_patch(face_circle2)
eye1_2 = Circle((42, 45), 6, facecolor='white', edgecolor='black')
eye2_2 = Circle((70, 45), 6, facecolor='white', edgecolor='black')
pupil1_2 = Circle((42, 45), 2, facecolor='black')
pupil2_2 = Circle((70, 45), 2, facecolor='black')
ax2.add_patch(eye1_2)
ax2.add_patch(eye2_2)
ax2.add_patch(pupil1_2)
ax2.add_patch(pupil2_2)
smile = patches.Arc((56, 75), 35, 25, theta1=0, theta2=180, color='black', linewidth=2)
ax2.add_patch(smile)
ax2.set_xlim(0, 112)
ax2.set_ylim(0, 112)
ax2.set_xticks([])
ax2.set_yticks([])
ax2.set_title('2. Cropped & Aligned\n(112×112)', fontsize=11, fontweight='bold')

# Step 3: Normalized output
ax3 = axes_bonus[2]
# Grid showing tensor representation
for i in range(4):
    for j in range(4):
        rect = Rectangle((i*28, j*28), 26, 26, facecolor='#3498DB', alpha=0.3, edgecolor='black')
        ax3.add_patch(rect)
ax3.text(56, 120, '[B, F, C, H, W]', ha='center', va='center', fontsize=10, fontweight='bold')
ax3.text(56, 100, 'Batch × 8 frames × 3 channels × 112 × 112', ha='center', va='center', fontsize=9)
ax3.set_xlim(0, 112)
ax3.set_ylim(0, 140)
ax3.set_xticks([])
ax3.set_yticks([])
ax3.set_title('3. Output Tensor\n(Ready for CNN)', fontsize=11, fontweight='bold')

# Add arrows between subplots
for i in range(2):
    axes_bonus[i].annotate('', xy=(1, 0.5), xytext=(1.02, 0.5),
                          xycoords='axes fraction', textcoords='axes fraction',
                          arrowprops=dict(arrowstyle='->', color='black', lw=2))

plt.tight_layout()
plt.savefig('evaluation/results/Face_Detection_Alignment_Process.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Face_Detection_Alignment_Process.png")

# ============================================
# SUMMARY
# ============================================

print("\n" + "="*60)
print("ALL VISUAL PREPROCESSING FIGURES GENERATED!")
print("="*60)
print("\n📁 Output directory: evaluation/results/")
print("\nGenerated files:")
print("  ✅ Figure_5.3_Facial_Frame_Extraction.png - Sequential frame extraction")
print("  ✅ Figure_5.4_Visual_Preprocessing_Pipeline.png - Complete pipeline")
print("  ✅ Face_Detection_Alignment_Process.png - Detailed MTCNN steps")
print("\n📊 Figure Descriptions:")
print("  • Fig 5.3: Shows 8 sequential frames with face detection bounding boxes")
print("  • Fig 5.4: Complete 6-step preprocessing pipeline visualization")
print("  • Bonus: MTCNN face detection and alignment process")
print("\n🎓 Ready for your thesis!")
print("="*60)