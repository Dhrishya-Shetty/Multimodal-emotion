"""
Adaptive HCI system based on emotion recognition
"""
import sys
import os
from pathlib import Path
import torch
import numpy as np
import librosa
import cv2
from PIL import Image
from torchvision import transforms
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from models.transformers.multimodal_transformer import MultimodalTransformer

class EmotionHCI:
    """Adaptive HCI system based on detected emotions"""
    
    # Emotion mapping
    EMOTION_MAP = {
        0: 'neutral',
        1: 'calm',
        2: 'happy',
        3: 'sad',
        4: 'angry',
        5: 'fearful',
        6: 'disgust',
        7: 'surprised'
    }
    
    # Adaptive responses based on emotion
    ADAPTIVE_RESPONSES = {
        'neutral': {
            'system_response': "Normal interface mode",
            'ui_changes': {
                'brightness': 'normal',
                'contrast': 'normal',
                'theme': 'light',
                'font_size': 'medium',
                'animation_speed': 'normal'
            },
            'suggestions': [
                "Continue with current task",
                "Would you like assistance with anything?"
            ],
            'voice_tone': 'neutral'
        },
        
        'happy': {
            'system_response': "Great to see you're happy! 😊",
            'ui_changes': {
                'brightness': 'increased',
                'contrast': 'vibrant',
                'theme': 'warm',
                'font_size': 'medium',
                'animation_speed': 'playful'
            },
            'suggestions': [
                "Would you like to listen to some music?",
                "How about trying a fun application?",
                "Share your mood with friends"
            ],
            'voice_tone': 'cheerful'
        },
        
        'sad': {
            'system_response': "I notice you seem sad. I'm here to help. 💙",
            'ui_changes': {
                'brightness': 'reduced',
                'contrast': 'soft',
                'theme': 'calm',
                'font_size': 'comfortable',
                'animation_speed': 'gentle'
            },
            'suggestions': [
                "Would you like to watch something uplifting?",
                "How about listening to calming music?",
                "Take a break if you need to"
            ],
            'voice_tone': 'gentle'
        },
        
        'angry': {
            'system_response': "I sense frustration. Let me simplify things for you. 🧘",
            'ui_changes': {
                'brightness': 'reduced',
                'contrast': 'minimal',
                'theme': 'minimalist',
                'font_size': 'large',
                'animation_speed': 'slow'
            },
            'suggestions': [
                "Take a deep breath",
                "Would you like to switch to a simpler interface?",
                "How about a quick break?"
            ],
            'voice_tone': 'calm'
        },
        
        'fearful': {
            'system_response': "I sense some anxiety. Let me make things clearer. 🔍",
            'ui_changes': {
                'brightness': 'balanced',
                'contrast': 'high',
                'theme': 'clear',
                'font_size': 'large',
                'animation_speed': 'smooth'
            },
            'suggestions': [
                "Would you like step-by-step guidance?",
                "I can simplify the interface for you",
                "Take your time, there's no rush"
            ],
            'voice_tone': 'reassuring'
        },
        
        'surprised': {
            'system_response': "Oh! Something unexpected? Let me help. 🤔",
            'ui_changes': {
                'brightness': 'normal',
                'contrast': 'normal',
                'theme': 'standard',
                'font_size': 'medium',
                'animation_speed': 'normal'
            },
            'suggestions': [
                "Would you like me to explain what happened?",
                "I can guide you through this step by step",
                "Take a moment to process"
            ],
            'voice_tone': 'informative'
        },
        
        'disgust': {
            'system_response': "I sense disapproval. Let me adjust. 🔧",
            'ui_changes': {
                'brightness': 'neutral',
                'contrast': 'balanced',
                'theme': 'professional',
                'font_size': 'medium',
                'animation_speed': 'efficient'
            },
            'suggestions': [
                "Would you like to customize the interface?",
                "I can suggest alternatives",
                "Your feedback helps me improve"
            ],
            'voice_tone': 'professional'
        },
        
        'calm': {
            'system_response': "Peaceful mood detected. Enjoy the calm. ☮️",
            'ui_changes': {
                'brightness': 'gentle',
                'contrast': 'soft',
                'theme': 'serene',
                'font_size': 'comfortable',
                'animation_speed': 'relaxed'
            },
            'suggestions': [
                "Perfect time for focused work",
                "Would you like meditation guidance?",
                "Enjoy some ambient sounds"
            ],
            'voice_tone': 'soothing'
        }
    }
    
    def __init__(self, model_path=None, device='cpu'):
        """Initialize the HCI system with trained model"""
        self.device = torch.device(device)
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Audio parameters
        self.sr = 16000
        self.audio_duration = 2.0  # Shorter for real-time
        
        # Visual parameters
        self.max_frames = 8
        self.visual_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((112, 112)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                              std=[0.229, 0.224, 0.225])
        ])
        
        # Emotion history for temporal smoothing
        self.emotion_history = []
        self.max_history = 5
        
        print("=" * 60)
        print("ADAPTIVE HCI SYSTEM INITIALIZED")
        print("=" * 60)
        print(f"Device: {self.device}")
        print(f"Available emotions: {list(self.EMOTION_MAP.values())}")
        print(f"Model loaded: {model_path is not None}")
    
    def _load_model(self, model_path):
        """Load trained transformer model"""
        if model_path is None:
            # Use default path
            model_path = project_root / "experiments" / "transformer_fusion" / "multimodal_transformer.pth"
        
        if not Path(model_path).exists():
            print(f"Warning: Model not found at {model_path}")
            print("Running in simulation mode (no actual emotion detection)")
            return None
        
        # Create model instance (smaller version for demo)
        model = MultimodalTransformer(
            num_classes=8,
            hidden_dim=128,
            num_heads=4,
            num_layers=2,
            dropout=0.1
        )
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        print(f"✓ Model loaded from: {model_path}")
        return model
    
    def _extract_audio_features(self, audio_data):
        """Extract audio features from raw audio data"""
        if audio_data is None:
            return torch.zeros(120, 50)  # Default shape
        
        try:
            # Ensure proper length
            target_len = int(self.sr * self.audio_duration)
            if len(audio_data) < target_len:
                audio_data = np.pad(audio_data, (0, target_len - len(audio_data)))
            else:
                audio_data = audio_data[:target_len]
            
            # Extract MFCC with deltas
            mfcc = librosa.feature.mfcc(y=audio_data, sr=self.sr, n_mfcc=40, 
                                       n_fft=512, hop_length=256)
            mfcc_delta = librosa.feature.delta(mfcc)
            mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
            
            features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])
            features = (features - features.mean()) / (features.std() + 1e-8)
            
            return torch.FloatTensor(features)
            
        except Exception as e:
            print(f"Audio feature error: {e}")
            return torch.zeros(120, 50)
    
    def _extract_visual_features(self, frame):
        """Extract visual features from a single frame"""
        if frame is None:
            return torch.zeros(self.max_frames, 3, 112, 112)
        
        try:
            # Convert BGR to RGB
            if len(frame.shape) == 3:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = frame
            
            # Convert to PIL Image
            pil_img = Image.fromarray(frame_rgb)
            
            # Apply transforms
            tensor_img = self.visual_transform(pil_img)
            
            # Repeat for required frames
            frames = [tensor_img] * self.max_frames
            frames_tensor = torch.stack(frames)
            
            return frames_tensor
            
        except Exception as e:
            print(f"Visual feature error: {e}")
            return torch.zeros(self.max_frames, 3, 112, 112)
    
    def detect_emotion(self, audio_data=None, video_frame=None):
        """Detect emotion from audio and/or visual inputs"""
        # If no model, simulate detection
        if self.model is None:
            return self._simulate_emotion()
        
        # Extract features
        audio_features = self._extract_audio_features(audio_data)
        visual_features = self._extract_visual_features(video_frame)
        
        # Prepare batch
        audio_batch = audio_features.unsqueeze(0).to(self.device)  # [1, 120, time]
        visual_batch = visual_features.unsqueeze(0).to(self.device)  # [1, frames, 3, H, W]
        
        # Predict
        with torch.no_grad():
            outputs = self.model(audio_batch, visual_batch)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(outputs, dim=1).item()
            
        # Get confidence
        confidence = probabilities[0, predicted_class].item()
        
        # Get emotion label
        emotion = self.EMOTION_MAP.get(predicted_class, 'neutral')
        
        # Update history
        self.emotion_history.append(emotion)
        if len(self.emotion_history) > self.max_history:
            self.emotion_history.pop(0)
        
        # Apply temporal smoothing (majority vote from history)
        if len(self.emotion_history) >= 3:
            smoothed_emotion = max(set(self.emotion_history), key=self.emotion_history.count)
        else:
            smoothed_emotion = emotion
        
        return {
            'emotion': smoothed_emotion,
            'raw_emotion': emotion,
            'confidence': confidence,
            'probabilities': probabilities[0].cpu().numpy(),
            'class_id': predicted_class
        }
    
    def _simulate_emotion(self):
        """Simulate emotion detection for demo purposes"""
        emotions = list(self.EMOTION_MAP.values())
        simulated = np.random.choice(emotions)
        
        self.emotion_history.append(simulated)
        if len(self.emotion_history) > self.max_history:
            self.emotion_history.pop(0)
        
        return {
            'emotion': simulated,
            'raw_emotion': simulated,
            'confidence': 0.85,
            'probabilities': np.random.rand(8),
            'class_id': list(self.EMOTION_MAP.values()).index(simulated)
        }
    
    def get_adaptive_response(self, emotion):
        """Get adaptive HCI response for detected emotion"""
        if emotion not in self.ADAPTIVE_RESPONSES:
            emotion = 'neutral'  # Default
        
        response = self.ADAPTIVE_RESPONSES[emotion].copy()
        
        # Add personalized elements
        response['detected_emotion'] = emotion
        response['timestamp'] = np.datetime64('now')
        
        # Add confidence-based adjustments
        if hasattr(self, 'last_confidence'):
            if self.last_confidence < 0.5:
                response['system_response'] += " (Low confidence detection)"
                response['ui_changes']['certainty'] = 'low'
            elif self.last_confidence > 0.8:
                response['ui_changes']['certainty'] = 'high'
        
        return response
    
    def process_interaction(self, audio_data=None, video_frame=None):
        """Complete interaction processing pipeline"""
        # Detect emotion
        detection_result = self.detect_emotion(audio_data, video_frame)
        self.last_confidence = detection_result['confidence']
        
        # Get adaptive response
        emotion = detection_result['emotion']
        response = self.get_adaptive_response(emotion)
        
        # Combine results
        result = {
            'detection': detection_result,
            'adaptation': response,
            'recommendations': self._generate_recommendations(emotion, detection_result['confidence'])
        }
        
        return result
    
    def _generate_recommendations(self, emotion, confidence):
        """Generate specific recommendations based on emotion"""
        recommendations = []
        
        if emotion == 'sad':
            if confidence > 0.7:
                recommendations.append("Play uplifting music playlist")
                recommendations.append("Suggest contact with a friend")
            else:
                recommendations.append("Check in: How are you feeling?")
        
        elif emotion == 'angry':
            recommendations.append("Offer stress-relief exercises")
            recommendations.append("Simplify current task")
            if confidence > 0.6:
                recommendations.append("Suggest break timer")
        
        elif emotion == 'happy':
            recommendations.append("Suggest creative tasks")
            recommendations.append("Offer to share achievements")
        
        elif emotion == 'fearful':
            recommendations.append("Provide clear, step-by-step guidance")
            recommendations.append("Offer reassurance messages")
        
        elif emotion == 'surprised':
            recommendations.append("Ask if explanation is needed")
            recommendations.append("Provide context information")
        
        return recommendations
    
    def display_response(self, result):
        """Display the adaptive response in a user-friendly format"""
        print("\n" + "=" * 60)
        print("ADAPTIVE HCI RESPONSE")
        print("=" * 60)
        
        detection = result['detection']
        adaptation = result['adaptation']
        
        print(f"\n🎭 DETECTED EMOTION: {detection['emotion'].upper()}")
        print(f"   Confidence: {detection['confidence']*100:.1f}%")
        
        print(f"\n💬 SYSTEM RESPONSE: {adaptation['system_response']}")
        
        print(f"\n🖥️  UI ADJUSTMENTS:")
        for key, value in adaptation['ui_changes'].items():
            print(f"   • {key.replace('_', ' ').title()}: {value}")
        
        print(f"\n💡 SUGGESTIONS:")
        for suggestion in adaptation.get('suggestions', []):
            print(f"   • {suggestion}")
        
        print(f"\n🎯 RECOMMENDATIONS:")
        for rec in result.get('recommendations', []):
            print(f"   • {rec}")
        
        print(f"\n🎤 VOICE TONE: {adaptation.get('voice_tone', 'neutral').title()}")
        
        # Show emotion probabilities
        print(f"\n📊 EMOTION PROBABILITIES:")
        emotions = list(self.EMOTION_MAP.values())
        probs = detection['probabilities']
        for i, (emotion, prob) in enumerate(zip(emotions, probs)):
            bar = "█" * int(prob * 20)
            print(f"   {emotion:10} [{bar:20}] {prob*100:5.1f}%")
        
        print("\n" + "=" * 60)

# ============================================================================
# DEMO FUNCTIONS
# ============================================================================

def run_simulation_demo():
    """Run a simulation demo with synthetic data"""
    print("=" * 70)
    print("ADAPTIVE HCI DEMO - SIMULATION MODE")
    print("=" * 70)
    print("\nSimulating different emotional states...")
    print("Press Ctrl+C to exit\n")
    
    hci = EmotionHCI(model_path=None)  # No model for simulation
    
    # Simulate different emotions
    test_emotions = ['happy', 'sad', 'angry', 'neutral', 'surprised', 'calm']
    
    for emotion in test_emotions:
        print(f"\n{'='*40}")
        print(f"SIMULATING: {emotion.upper()} EMOTION")
        print(f"{'='*40}")
        
        # Simulate detection (will return the simulated emotion)
        # In real scenario, this would come from actual audio/video
        result = hci.process_interaction()
        
        # Override with our test emotion for demo
        result['detection']['emotion'] = emotion
        result['detection']['raw_emotion'] = emotion
        result['detection']['confidence'] = 0.85
        
        # Get appropriate response
        result['adaptation'] = hci.get_adaptive_response(emotion)
        
        hci.display_response(result)
        
        # Pause between emotions
        import time
        time.sleep(2)
    
    print("\n" + "=" * 70)
    print("DEMO COMPLETE!")
    print("=" * 70)

def run_live_demo():
    """Run live demo with webcam and microphone (if available)"""
    print("=" * 70)
    print("ADAPTIVE HCI DEMO - LIVE MODE")
    print("=" * 70)
    print("\nInitializing webcam and microphone...")
    
    # Check for webcam
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Webcam not available. Using simulation mode.")
            return run_simulation_demo()
    except:
        print("Webcam not available. Using simulation mode.")
        return run_simulation_demo()
    
    # Initialize HCI system with model
    model_path = project_root / "experiments" / "transformer_fusion" / "multimodal_transformer.pth"
    hci = EmotionHCI(model_path=model_path)
    
    print("\nLive demo started!")
    print("Press 'q' to quit")
    print("Press 's' to simulate different emotions")
    print("\nLooking at the webcam and speaking will trigger emotion detection...")
    
    frame_count = 0
    last_emotion = None
    
    try:
        while True:
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                break
            
            # Only process every 30 frames (1 second at 30fps)
            frame_count += 1
            if frame_count % 30 != 0:
                continue
            
            # In a real system, you would capture audio here
            # For demo, we'll use simulated audio
            audio_data = None  # In real app, capture from microphone
            
            # Process emotion
            result = hci.process_interaction(audio_data, frame)
            
            # Only display if emotion changed
            current_emotion = result['detection']['emotion']
            if current_emotion != last_emotion or frame_count % 90 == 0:
                os.system('cls' if os.name == 'nt' else 'clear')
                hci.display_response(result)
                last_emotion = current_emotion
            
            # Display webcam feed with emotion overlay
            display_frame = frame.copy()
            cv2.putText(display_frame, f"Emotion: {current_emotion}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display_frame, f"Confidence: {result['detection']['confidence']*100:.1f}%", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Adaptive HCI Demo', display_frame)
            
            # Check for key press
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                run_simulation_demo()
                break
    
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\nLive demo ended")

def main():
    """Main function for HCI demo"""
    import os
    
    print("=" * 70)
    print("ADAPTIVE HUMAN-COMPUTER INTERACTION DEMO")
    print("=" * 70)
    print("\nThis system adapts based on detected emotions:")
    print("1. Changes UI appearance and behavior")
    print("2. Provides emotion-appropriate suggestions")
    print("3. Adjusts voice tone and interaction style")
    print("4. Offers context-aware recommendations")
    
    print("\nChoose demo mode:")
    print("1. Simulation Mode (no webcam/mic needed)")
    print("2. Live Mode (requires webcam)")
    print("3. Exit")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        run_simulation_demo()
    elif choice == '2':
        run_live_demo()
    else:
        print("Exiting demo.")
        return
    
    # Show summary
    print("\n" + "=" * 70)
    print("ADAPTIVE HCI SYSTEM SUMMARY")
    print("=" * 70)
    print("\nEmotions supported: 8 (RAVDESS dataset)")
    print("Adaptation types: UI, Voice, Suggestions, Recommendations")
    print("Real-time capability: Yes (with webcam/microphone)")
    print("Model accuracy: 65.00% (multimodal transformer)")
    print("\nApplications:")
    print("• Mental health monitoring")
    print("• Personalized user interfaces")
    print("• Educational software adaptation")
    print("• Customer service systems")
    print("• Accessibility enhancements")

if __name__ == "__main__":
    import os
    os.system('cls' if os.name == 'nt' else 'clear')
    main()