"""
Simplified Adaptive HCI system without torchvision dependencies
"""
import sys
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

class EmotionHCI:
    """Simplified Adaptive HCI system"""
    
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
        """Initialize the HCI system"""
        self.device = device
        self.emotion_history = []
        self.max_history = 5
        
        # Load model if available
        self.model = None
        if model_path and Path(model_path).exists():
            try:
                self._load_model(model_path)
            except:
                print("Model loading failed, using simulation mode")
                self.model = None
        else:
            print("No model found, using simulation mode")
    
    def _load_model(self, model_path):
        """Load trained model (simplified)"""
        try:
            import torch
            from models.transformers.multimodal_transformer import MultimodalTransformer
            
            model = MultimodalTransformer(
                num_classes=8,
                hidden_dim=128,
                num_heads=4,
                num_layers=2,
                dropout=0.1
            )
            
            checkpoint = torch.load(model_path, map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            self.model = model
            print(f"✓ Model loaded from: {model_path}")
            return True
        except Exception as e:
            print(f"Model load error: {e}")
            return False
    
    def detect_emotion_simulated(self, emotion=None):
        """Simulate emotion detection"""
        if emotion:
            detected_emotion = emotion
            confidence = 0.85
        else:
            # Random simulation
            emotions = list(self.EMOTION_MAP.values())
            detected_emotion = np.random.choice(emotions)
            confidence = np.random.uniform(0.7, 0.95)
        
        # Update history
        self.emotion_history.append(detected_emotion)
        if len(self.emotion_history) > self.max_history:
            self.emotion_history.pop(0)
        
        # Apply temporal smoothing
        if len(self.emotion_history) >= 3:
            smoothed_emotion = max(set(self.emotion_history), key=self.emotion_history.count)
        else:
            smoothed_emotion = detected_emotion
        
        # Generate random probabilities
        probs = np.random.rand(8)
        probs[list(self.EMOTION_MAP.values()).index(smoothed_emotion)] = confidence
        probs = probs / probs.sum()
        
        return {
            'emotion': smoothed_emotion,
            'raw_emotion': detected_emotion,
            'confidence': confidence,
            'probabilities': probs,
            'class_id': list(self.EMOTION_MAP.values()).index(smoothed_emotion)
        }
    
    def get_adaptive_response(self, emotion):
        """Get adaptive HCI response for detected emotion"""
        if emotion not in self.ADAPTIVE_RESPONSES:
            emotion = 'neutral'
        
        response = self.ADAPTIVE_RESPONSES[emotion].copy()
        response['detected_emotion'] = emotion
        response['timestamp'] = str(np.datetime64('now'))
        
        return response
    
    def process_interaction(self, emotion=None):
        """Complete interaction processing pipeline"""
        detection_result = self.detect_emotion_simulated(emotion)
        emotion = detection_result['emotion']
        response = self.get_adaptive_response(emotion)
        
        result = {
            'detection': detection_result,
            'adaptation': response,
            'recommendations': self._generate_recommendations(emotion, detection_result['confidence'])
        }
        
        return result
    
    def _generate_recommendations(self, emotion, confidence):
        """Generate specific recommendations"""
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
        """Display the adaptive response"""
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
    """Run simulation demo with all emotions"""
    print("=" * 70)
    print("ADAPTIVE HCI DEMO - SIMULATION MODE")
    print("=" * 70)
    print("\nDemonstrating adaptive responses for different emotions...")
    print("Press Ctrl+C to exit\n")
    
    hci = EmotionHCI()
    
    # Test all emotions
    test_emotions = ['happy', 'sad', 'angry', 'neutral', 'surprised', 'calm', 'fearful', 'disgust']
    
    for emotion in test_emotions:
        print(f"\n{'='*40}")
        print(f"EMOTION: {emotion.upper()}")
        print(f"{'='*40}")
        
        # Process interaction with specific emotion
        result = hci.process_interaction(emotion=emotion)
        hci.display_response(result)
        
        # Pause between emotions
        import time
        time.sleep(2)
    
    print("\n" + "=" * 70)
    print("DEMO COMPLETE!")
    print("=" * 70)

def run_interactive_demo():
    """Run interactive demo where user selects emotions"""
    print("=" * 70)
    print("ADAPTIVE HCI DEMO - INTERACTIVE MODE")
    print("=" * 70)
    print("\nSelect emotions to see adaptive responses")
    print("Type 'exit' to quit\n")
    
    hci = EmotionHCI()
    
    emotions = ['happy', 'sad', 'angry', 'neutral', 'surprised', 'calm', 'fearful', 'disgust']
    
    while True:
        print("\nAvailable emotions:")
        for i, e in enumerate(emotions, 1):
            print(f"  {i}. {e}")
        
        choice = input("\nEnter emotion number (1-8) or 'exit': ").strip()
        
        if choice.lower() == 'exit':
            break
        
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(emotions):
                emotion = emotions[idx]
                result = hci.process_interaction(emotion=emotion)
                hci.display_response(result)
            else:
                print("Invalid choice. Please enter 1-8.")
        except ValueError:
            print("Please enter a number or 'exit'.")

def main():
    """Main function for HCI demo"""
    import os
    os.system('cls' if os.name == 'nt' else 'clear')
    
    print("=" * 70)
    print("ADAPTIVE HUMAN-COMPUTER INTERACTION DEMO")
    print("=" * 70)
    print("\nThis system adapts based on detected emotions:")
    print("1. Changes UI appearance and behavior")
    print("2. Provides emotion-appropriate suggestions")
    print("3. Adjusts voice tone and interaction style")
    print("4. Offers context-aware recommendations")
    
    print("\nSelect demo mode:")
    print("1. Simulation Mode (automatic emotion cycling)")
    print("2. Interactive Mode (choose emotions manually)")
    print("3. Exit")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        run_simulation_demo()
    elif choice == '2':
        run_interactive_demo()
    else:
        print("Exiting demo.")
        return
    
    # Show summary
    print("\n" + "=" * 70)
    print("ADAPTIVE HCI SYSTEM SUMMARY")
    print("=" * 70)
    print("\n Emotions supported: 8 (RAVDESS dataset)")
    print(" Adaptation types: UI, Voice, Suggestions, Recommendations")
    print(" Model accuracy: 65.00% (multimodal transformer)")
    print("\n Applications:")
    print("   • Mental health monitoring")
    print("   • Personalized user interfaces")
    print("   • Educational software adaptation")
    print("   • Customer service systems")
    print("   • Accessibility enhancements")

if __name__ == "__main__":
    main()