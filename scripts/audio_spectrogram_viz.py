"""
Audio Spectrogram Processing Visualization
Shows waveform, Mel spectrogram, and MFCC features
"""
import matplotlib.pyplot as plt
import numpy as np
import librosa
import librosa.display
import soundfile as sf
from pathlib import Path
import os

os.makedirs('evaluation/results', exist_ok=True)

print("="*60)
print("AUDIO SPECTROGRAM VISUALIZATION")
print("="*60)

# Find a sample audio file from RAVDESS
project_root = Path.cwd()
audio_path = project_root / "data" / "raw" / "RAVDESS" / "Audio_Speech_Actors_01-24" / "Actor_01" / "03-01-01-01-01-01-01.wav"

if not audio_path.exists():
    # Try alternative path
    audio_path = project_root / "data" / "raw" / "RAVDESS" / "Audio_Speech_Actors_01-24" / "Actor_01" / "03-01-01-01-01-02-01.wav"

print(f"\nLoading audio from: {audio_path.name}")

# Load audio
audio, sr = librosa.load(audio_path, sr=22050, duration=3.0)

# ============================================
# FIGURE 1: Waveform
# ============================================

print("\n1. Generating Waveform...")

fig1, ax1 = plt.subplots(figsize=(14, 4))
time = np.linspace(0, len(audio)/sr, len(audio))
ax1.plot(time, audio, color='#3498DB', linewidth=0.8)
ax1.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Amplitude', fontsize=12, fontweight='bold')
ax1.set_title('Audio Waveform - RAVDESS Sample', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xlim([0, 3])

plt.tight_layout()
plt.savefig('evaluation/results/Audio_Waveform.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Audio_Waveform.png")

# ============================================
# FIGURE 2: Mel Spectrogram
# ============================================

print("\n2. Generating Mel Spectrogram...")

fig2, ax2 = plt.subplots(figsize=(14, 6))

# Compute Mel spectrogram
n_mels = 128
hop_length = 512
mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels, hop_length=hop_length)
mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

img = librosa.display.specshow(mel_spec_db, sr=sr, hop_length=hop_length, 
                                x_axis='time', y_axis='mel', ax=ax2, cmap='viridis')
ax2.set_title('Mel Spectrogram', fontsize=14, fontweight='bold')
ax2.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Mel Frequency (Hz)', fontsize=12, fontweight='bold')
plt.colorbar(img, ax=ax2, format='%+2.0f dB')

plt.tight_layout()
plt.savefig('evaluation/results/Audio_Mel_Spectrogram.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Audio_Mel_Spectrogram.png")

# ============================================
# FIGURE 3: MFCC Features
# ============================================

print("\n3. Generating MFCC Features...")

fig3, ax3 = plt.subplots(figsize=(14, 6))

# Extract MFCC
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, n_fft=2048, hop_length=512)
img = librosa.display.specshow(mfcc, sr=sr, hop_length=512, x_axis='time', ax=ax3, cmap='coolwarm')
ax3.set_title('MFCC Features (13 Coefficients)', fontsize=14, fontweight='bold')
ax3.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
ax3.set_ylabel('MFCC Coefficient', fontsize=12, fontweight='bold')
plt.colorbar(img, ax=ax3)

plt.tight_layout()
plt.savefig('evaluation/results/Audio_MFCC_Features.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Audio_MFCC_Features.png")

# ============================================
# FIGURE 4: Combined Audio Features (All in one)
# ============================================

print("\n4. Generating Combined Audio Features Figure...")

fig4, axes = plt.subplots(3, 1, figsize=(14, 12))

# Waveform
axes[0].plot(time, audio, color='#3498DB', linewidth=0.8)
axes[0].set_xlabel('Time (seconds)', fontsize=11)
axes[0].set_ylabel('Amplitude', fontsize=11)
axes[0].set_title('(a) Audio Waveform', fontsize=12, fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[0].set_xlim([0, 3])

# Mel Spectrogram
mel_spec_db = librosa.power_to_db(librosa.feature.melspectrogram(y=audio, sr=sr), ref=np.max)
img1 = librosa.display.specshow(mel_spec_db, sr=sr, hop_length=512, x_axis='time', y_axis='mel', ax=axes[1], cmap='viridis')
axes[1].set_title('(b) Mel Spectrogram', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Time (seconds)', fontsize=11)
axes[1].set_ylabel('Mel Frequency (Hz)', fontsize=11)
plt.colorbar(img1, ax=axes[1], format='%+2.0f dB')

# MFCC
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
img2 = librosa.display.specshow(mfcc, sr=sr, hop_length=512, x_axis='time', ax=axes[2], cmap='coolwarm')
axes[2].set_title('(c) MFCC Features', fontsize=12, fontweight='bold')
axes[2].set_xlabel('Time (seconds)', fontsize=11)
axes[2].set_ylabel('MFCC Coefficient', fontsize=11)
plt.colorbar(img2, ax=axes[2])

plt.suptitle('Audio Feature Extraction Pipeline', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('evaluation/results/Audio_Features_Combined.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Audio_Features_Combined.png")

# ============================================
# FIGURE 5: Audio Processing Pipeline Diagram
# ============================================

print("\n5. Generating Audio Processing Pipeline...")

fig5, ax5 = plt.subplots(figsize=(12, 3))
ax5.axis('off')

# Create pipeline visualization
steps = ['Raw Audio\n(.wav file)', 'Preprocessing\n(Padding/Normalization)', 
         'Feature Extraction\n(MFCC/Mel Spec)', 'CNN/Transformer\nInput Tensor']

x_pos = [0, 0.33, 0.66, 1.0]

for i, (step, x) in enumerate(zip(steps, x_pos)):
    # Box
    rect = plt.Rectangle((x-0.12, 0.3), 0.24, 0.4, fill=True, facecolor='#3498DB', alpha=0.3, edgecolor='black', linewidth=2)
    ax5.add_patch(rect)
    # Text
    ax5.text(x, 0.5, step, ha='center', va='center', fontsize=10, fontweight='bold')
    # Arrow
    if i < len(steps)-1:
        ax5.annotate('', xy=(x+0.15, 0.5), xytext=(x+0.12, 0.5),
                    arrowprops=dict(arrowstyle='->', color='black', lw=2))

ax5.set_xlim([-0.2, 1.2])
ax5.set_ylim([0, 1])
ax5.set_title('Audio Processing Pipeline', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('evaluation/results/Audio_Processing_Pipeline.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: evaluation/results/Audio_Processing_Pipeline.png")

print("\n✅ Audio spectrogram visualizations generated successfully!")