"""
Flask Web Application for Enhanced Emotion Classification
"""

from flask import Flask, render_template, request, jsonify
from enhanced_emotion_classifier import EnhancedEmotionClassifier
import os

app = Flask(__name__)

# Initialize classifier
classifier = None

def load_classifier():
    """Load the emotion classifier"""
    global classifier
    if classifier is None:
        classifier = EnhancedEmotionClassifier()
        try:
            classifier.load_models('models')
            print("✓ Models loaded successfully")
        except Exception as e:
            print(f"⚠ Error loading models: {e}")
            print("⚠ Using fallback mode (keyword-based only)")
    return classifier

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Predict emotions from text"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        context = data.get('context', '').strip()
        
        if not text:
            return jsonify({
                'success': False,
                'error': 'Please enter some text'
            })
        
        # Load classifier
        clf = load_classifier()
        
        # Prepare context
        use_context = None
        if context:
            use_context = [line.strip() for line in context.split('\n') if line.strip()]
        
        # Predict
        result = clf.predict_emotions(text, threshold=0.3, use_context=use_context)
        
        # Helper function to convert numpy types to native Python types
        def convert_to_native(obj):
            """Convert numpy types to native Python types for JSON serialization"""
            import numpy as np
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_to_native(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            return obj
        
        # Format response and convert numpy types
        response = {
            'success': True,
            'text': str(result['text']),
            'emotions': [str(e) for e in result.get('emotions', [])],
            'emotion_scores': convert_to_native(result.get('emotion_scores', {})),
            'intensities': convert_to_native(result.get('intensities', {})),
            'is_sarcastic': bool(result.get('is_sarcastic', False)),
            'sarcasm_score': float(result.get('sarcasm_score', 0.0)),
            'has_emoji': bool(result['metadata'].get('has_emoji', False)),
            'emoji_emotions': [str(e) for e in result['metadata'].get('emoji_emotions', [])],
            'has_slang': bool(result['metadata'].get('has_slang', False)),
            'slang_words': [str(w) for w in result['metadata'].get('slang_words', [])],
            'context_emotion': str(result.get('context_emotion')) if result.get('context_emotion') else None,
            'context_confidence': float(result.get('context_confidence', 0.0))
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    # Load classifier on startup
    load_classifier()
    app.run(debug=True, host='0.0.0.0', port=5000)

