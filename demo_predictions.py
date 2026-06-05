"""
Demo Script for Enhanced Emotion Classification
Shows all novelty features in action
"""

from enhanced_emotion_classifier import EnhancedEmotionClassifier
from pathlib import Path
import json

def print_prediction_results(result):
    """Pretty print prediction results"""
    print("\n" + "=" * 70)
    print(f"Text: {result['text']}")
    print("=" * 70)
    
    # Multi-label emotions
    if 'emotions' in result:
        print(f"\n🎭 Detected Emotions (Multi-label): {', '.join(result['emotions'])}")
        if 'emotion_scores' in result:
            print("   Emotion Scores:")
            for emotion, score in result['emotion_scores'].items():
                print(f"     - {emotion}: {score:.3f}")
    
    # Intensity
    if 'intensities' in result:
        print(f"\n📊 Emotion Intensities:")
        for emotion, intensity in result['intensities'].items():
            if intensity > 0.1:  # Only show significant intensities
                bar = '█' * int(intensity * 20)
                print(f"     - {emotion}: {bar} {intensity:.2f}")
    
    # Sarcasm
    if 'is_sarcastic' in result:
        sarcasm_icon = "😏" if result['is_sarcastic'] else "😐"
        print(f"\n{sarcasm_icon} Sarcasm Detection: {'Sarcastic' if result['is_sarcastic'] else 'Not Sarcastic'}")
        if 'sarcasm_score' in result:
            print(f"   Confidence: {result['sarcasm_score']:.3f}")
    
    # Context
    if 'context_emotion' in result:
        print(f"\n🔍 Context-Aware Emotion: {result['context_emotion']}")
        print(f"   Confidence: {result['context_confidence']:.3f}")
    
    # Metadata
    metadata = result.get('metadata', {})
    if metadata.get('has_emoji'):
        print(f"\n😀 Emoji Detected: Yes")
        if metadata.get('emoji_emotions'):
            print(f"   Emoji Emotions: {', '.join(metadata['emoji_emotions'])}")
    
    if metadata.get('has_slang'):
        print(f"\n💬 Slang Detected: Yes")
        if metadata.get('slang_words'):
            print(f"   Slang Words: {', '.join(metadata['slang_words'])}")
    
    print("\n" + "=" * 70)

def demo_basic_predictions():
    """Demo basic predictions"""
    print("\n" + "=" * 70)
    print("DEMO 1: Basic Multi-label Emotion Detection")
    print("=" * 70)
    
    classifier = EnhancedEmotionClassifier()
    
    # Try to load models
    try:
        classifier.load_models('models')
        print("✓ Models loaded successfully")
    except:
        print("⚠ Models not found. Please run train_enhanced_model.py first")
        return
    
    test_cases = [
        "I'm so happy and excited about this!",
        "I feel sad and disappointed at the same time",
        "I'm angry and frustrated with this situation",
        "I'm surprised and a bit scared",
    ]
    
    for text in test_cases:
        result = classifier.predict_emotions(text)
        print_prediction_results(result)

def demo_sarcasm_detection():
    """Demo sarcasm detection"""
    print("\n" + "=" * 70)
    print("DEMO 2: Sarcasm Detection")
    print("=" * 70)
    
    classifier = EnhancedEmotionClassifier()
    
    try:
        classifier.load_models('models')
    except:
        print("⚠ Models not found. Please run train_enhanced_model.py first")
        return
    
    sarcastic_texts = [
        "Oh great, another Monday! Just what I needed!",
        "Yeah right, that's exactly what I wanted to hear.",
        "Perfect! My car broke down on the way to work.",
        "I love waiting in line for hours!",
    ]
    
    non_sarcastic_texts = [
        "I'm so happy to see you!",
        "This is the best day ever!",
        "What a wonderful surprise!",
    ]
    
    print("\n--- Sarcastic Examples ---")
    for text in sarcastic_texts:
        result = classifier.predict_emotions(text)
        print_prediction_results(result)
    
    print("\n--- Non-Sarcastic Examples ---")
    for text in non_sarcastic_texts:
        result = classifier.predict_emotions(text)
        print_prediction_results(result)

def demo_emoji_awareness():
    """Demo emoji-aware processing"""
    print("\n" + "=" * 70)
    print("DEMO 3: Emoji-Aware Emotion Detection")
    print("=" * 70)
    
    classifier = EnhancedEmotionClassifier()
    
    try:
        classifier.load_models('models')
    except:
        print("⚠ Models not found. Please run train_enhanced_model.py first")
        return
    
    emoji_texts = [
        "I'm so happy! 😊",
        "I feel sad 😢",
        "I'm angry! 😠",
        "I love you! ❤️",
        "I'm scared 😨",
        "Wow! 😲",
    ]
    
    for text in emoji_texts:
        result = classifier.predict_emotions(text)
        print_prediction_results(result)

def demo_context_awareness():
    """Demo context-aware emotion detection"""
    print("\n" + "=" * 70)
    print("DEMO 4: Context-Aware Emotion Detection")
    print("=" * 70)
    
    classifier = EnhancedEmotionClassifier()
    
    try:
        classifier.load_models('models')
    except:
        print("⚠ Models not found. Please run train_enhanced_model.py first")
        return
    
    context_examples = [
        {
            'context': ["I lost my job today.", "My car broke down."],
            'target': "It's fine."
        },
        {
            'context': ["I got the promotion!", "I won the lottery!"],
            'target': "It's fine."
        },
        {
            'context': ["My dog passed away.", "I'm all alone."],
            'target': "I'm okay."
        },
        {
            'context': ["I got accepted to Harvard!", "I'm so excited!"],
            'target': "I'm okay."
        },
    ]
    
    for example in context_examples:
        result = classifier.predict_emotions(
            example['target'],
            use_context=example['context']
        )
        print_prediction_results(result)

def demo_slang_detection():
    """Demo slang detection"""
    print("\n" + "=" * 70)
    print("DEMO 5: Slang Detection")
    print("=" * 70)
    
    classifier = EnhancedEmotionClassifier()
    
    try:
        classifier.load_models('models')
    except:
        print("⚠ Models not found. Please run train_enhanced_model.py first")
        return
    
    slang_texts = [
        "That's lit! I'm so excited!",
        "I'm lowkey sad about it tbh",
        "OMG that's amazing!",
        "I got ghosted and I'm salty about it",
        "YOLO! Let's do this!",
    ]
    
    for text in slang_texts:
        result = classifier.predict_emotions(text)
        print_prediction_results(result)

def demo_intensity_detection():
    """Demo emotion intensity detection"""
    print("\n" + "=" * 70)
    print("DEMO 6: Emotion Intensity Detection")
    print("=" * 70)
    
    classifier = EnhancedEmotionClassifier()
    
    try:
        classifier.load_models('models')
    except:
        print("⚠ Models not found. Please run train_enhanced_model.py first")
        return
    
    intensity_texts = [
        "I'm slightly happy",
        "I'm happy",
        "I'm very happy",
        "I'm extremely happy",
        "I'm incredibly sad",
        "I'm a bit angry",
        "I'm really angry",
    ]
    
    for text in intensity_texts:
        result = classifier.predict_emotions(text)
        print_prediction_results(result)

def demo_comprehensive():
    """Comprehensive demo with all features"""
    print("\n" + "=" * 70)
    print("COMPREHENSIVE DEMO: All Features Combined")
    print("=" * 70)
    
    classifier = EnhancedEmotionClassifier()
    
    try:
        classifier.load_models('models')
        print("✓ Models loaded successfully")
    except:
        print("⚠ Models not found. Please run train_enhanced_model.py first")
        return
    
    comprehensive_examples = [
        {
            'text': "Oh great! 😒 Another Monday! Just what I needed!",
            'context': ["I have a huge deadline tomorrow.", "I didn't sleep well."]
        },
        {
            'text': "I'm so incredibly happy and excited! 😊❤️",
            'context': ["I got the job!", "I'm moving to my dream city!"]
        },
        {
            'text': "That's lit! OMG I'm so happy!",
            'context': None
        },
        {
            'text': "It's fine.",
            'context': ["I lost everything.", "My life is falling apart."]
        },
        {
            'text': "It's fine.",
            'context': ["I got everything I wanted.", "Life is perfect."]
        },
    ]
    
    for example in comprehensive_examples:
        result = classifier.predict_emotions(
            example['text'],
            use_context=example['context']
        )
        print_prediction_results(result)

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("ENHANCED EMOTION CLASSIFICATION SYSTEM - DEMO")
    print("=" * 70)
    print("\nThis demo showcases all novelty features:")
    print("1. Multi-label emotion classification")
    print("2. Emotion intensity detection")
    print("3. Sarcasm detection")
    print("4. Slang detection")
    print("5. Emoji-aware processing")
    print("6. Context-aware emotion detection")
    print("\n" + "=" * 70)
    
    # Run all demos
    try:
        demo_basic_predictions()
        demo_sarcasm_detection()
        demo_emoji_awareness()
        demo_context_awareness()
        demo_slang_detection()
        demo_intensity_detection()
        demo_comprehensive()
        
        print("\n" + "=" * 70)
        print("All demos completed!")
        print("=" * 70)
    except Exception as e:
        print(f"\nError: {e}")
        print("Please make sure you have trained the models first by running:")
        print("  python train_enhanced_model.py")

