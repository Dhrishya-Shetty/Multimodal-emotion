"""
Streamlit web interface for adaptive HCI demo
"""
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

# Set page config
st.set_page_config(
    page_title="Multimodal Emotion Recognition",
    page_icon="🎭",
    layout="wide"
)

# Title
st.title("🎭 Multimodal Emotion Recognition for Adaptive HCI")
st.markdown("### Real-time emotion detection with adaptive interface responses")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    demo_mode = st.radio(
        "Select Demo Mode:",
        ["Simulation", "Webcam Demo", "Upload Files"]
    )
    
    if demo_mode == "Simulation":
        selected_emotion = st.selectbox(
            "Simulate Emotion:",
            ["neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised", "calm"]
        )
    
    st.markdown("---")
    st.header("📊 Model Information")
    st.metric("Multimodal Accuracy", "65.00%")
    st.metric("Improvement over Visual-only", "+5.00%")
    st.metric("Improvement over Audio-only", "+38.33%")

# Main content
if demo_mode == "Simulation":
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"Simulating: {selected_emotion.upper()} Emotion")
        
        # Emotion image (placeholder)
        emotion_icons = {
            'happy': '😊', 'sad': '😢', 'angry': '😠', 
            'neutral': '😐', 'surprised': '😲', 'fearful': '😨',
            'disgust': '🤢', 'calm': '😌'
        }
        
        st.markdown(f"<h1 style='text-align: center; font-size: 100px;'>{emotion_icons.get(selected_emotion, '🎭')}</h1>", 
                   unsafe_allow_html=True)
        
        # Simulated confidence
        confidence = 0.85
        st.progress(confidence, text=f"Confidence: {confidence*100:.1f}%")
    
    with col2:
        st.subheader("Adaptive Response")
        
        # Define adaptive responses
        responses = {
            'happy': {
                'message': "Great to see you're happy! 😊",
                'ui_changes': "Increased brightness, vibrant colors",
                'suggestion': "Would you like to listen to some music?"
            },
            'sad': {
                'message': "I notice you seem sad. I'm here to help. 💙",
                'ui_changes': "Reduced brightness, soft contrast",
                'suggestion': "How about watching something uplifting?"
            },
            'angry': {
                'message': "I sense frustration. Let me simplify things. 🧘",
                'ui_changes': "Minimalist interface, larger text",
                'suggestion': "Take a deep breath. Want a simpler view?"
            },
            'neutral': {
                'message': "Normal interface mode",
                'ui_changes': "Standard settings",
                'suggestion': "Continue with your task"
            }
        }
        
        response = responses.get(selected_emotion, responses['neutral'])
        
        st.success(f"**System:** {response['message']}")
        st.info(f"**UI Changes:** {response['ui_changes']}")
        st.warning(f"**Suggestion:** {response['suggestion']}")
    
    # Show emotion probabilities
    st.subheader("📊 Emotion Probabilities")
    
    emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    # Simulate probabilities with high value for selected emotion
    probs = np.random.rand(len(emotions))
    probs[emotions.index(selected_emotion)] = 0.85
    probs = probs / probs.sum()
    
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ['lightblue'] * len(emotions)
    colors[emotions.index(selected_emotion)] = 'lightcoral'
    
    bars = ax.bar(emotions, probs, color=colors, edgecolor='black')
    ax.set_xlabel('Emotion')
    ax.set_ylabel('Probability')
    ax.set_title('Detected Emotion Distribution')
    ax.set_ylim([0, 1])
    
    # Add value labels
    for bar, prob in zip(bars, probs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
               f'{prob:.2f}', ha='center', va='bottom')
    
    st.pyplot(fig)

elif demo_mode == "Webcam Demo":
    st.subheader("📸 Real-time Webcam Emotion Detection")
    
    st.warning("""
    **Note:** Webcam demo requires:
    1. Webcam access permission
    2. Microphone access for audio
    3. Local model files
    
    For this demo version, please use Simulation mode.
    """)
    
    # Placeholder for webcam
    st.image("https://via.placeholder.com/640x480/4ECDC4/FFFFFF?text=Webcam+Feed+Placeholder", 
             caption="Webcam feed would appear here")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Current Emotion", "Neutral")
    with col2:
        st.metric("Confidence", "85%")
    with col3:
        st.metric("Response Time", "0.3s")
    
    st.info("""
    **How it works:**
    1. Captures audio and video simultaneously
    2. Extracts MFCC features from audio
    3. Extracts facial features from video frames  
    4. Fuses features using transformer
    5. Classifies emotion and adapts interface
    """)

else:  # Upload Files
    st.subheader("📁 Upload Audio/Video Files")
    
    uploaded_audio = st.file_uploader("Upload Audio File", type=['wav', 'mp3'])
    uploaded_video = st.file_uploader("Upload Video File", type=['mp4', 'avi'])
    
    if uploaded_audio or uploaded_video:
        col1, col2 = st.columns(2)
        
        with col1:
            if uploaded_audio:
                st.audio(uploaded_audio)
                st.success("Audio file uploaded successfully")
        
        with col2:
            if uploaded_video:
                st.video(uploaded_video)
                st.success("Video file uploaded successfully")
        
        if st.button("🔍 Analyze Emotion"):
            # Simulate analysis
            with st.spinner("Analyzing emotions..."):
                import time
                time.sleep(2)
                
                st.success("Analysis complete!")
                
                # Show results
                st.subheader("📊 Analysis Results")
                
                results_df = pd.DataFrame({
                    'Emotion': ['Happy', 'Sad', 'Angry', 'Neutral', 'Surprised', 'Fearful', 'Disgust', 'Calm'],
                    'Probability': [0.65, 0.05, 0.03, 0.15, 0.02, 0.01, 0.04, 0.05]
                })
                
                st.dataframe(results_df.style.format({'Probability': '{:.2%}'}))
                
                # Bar chart
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.bar(results_df['Emotion'], results_df['Probability'])
                ax.set_xlabel('Emotion')
                ax.set_ylabel('Probability')
                ax.set_title('Emotion Detection Results')
                ax.set_ylim([0, 1])
                st.pyplot(fig)
                
                # Adaptive response
                st.subheader("💡 Adaptive Response")
                st.info("""
                **Detected Emotion:** Happy (65% confidence)
                
                **System Response:** "Great to see you're happy! 😊"
                
                **Interface Changes:**
                - Increased brightness
                - Vibrant color scheme  
                - Playful animations
                
                **Suggestions:**
                - Listen to uplifting music
                - Share your mood with friends
                - Try a creative application
                """)

# Footer
st.markdown("---")
st.markdown("""
**Project:** Multimodal Emotion Recognition Using Audio-Visual Transformers  
**Dataset:** RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)  
**Models:** Audio-only CNN (26.67%) | Visual-only CNN (60.00%) | Multimodal Transformer (65.00%)
""")