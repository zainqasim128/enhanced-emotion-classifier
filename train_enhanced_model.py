"""
Main Training Script for Enhanced Emotion Classification
Trains all models with novelty features
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from enhanced_emotion_classifier import EnhancedEmotionClassifier
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load and prepare all datasets"""
    print("=" * 60)
    print("Loading and Preparing Datasets")
    print("=" * 60)
    
    datasets_dir = Path("datasets")
    
    # Load base emotion data
    print("\n1. Loading base emotion dataset...")
    train_data = pd.read_csv('train.txt', header=None, sep=';', names=['Comment', 'Emotion'], encoding='utf-8')
    print(f"   Loaded {len(train_data)} examples")
    
    # Load multi-label data
    print("\n2. Loading multi-label dataset...")
    if (datasets_dir / 'multilabel_emotions.csv').exists():
        multilabel_data = pd.read_csv(datasets_dir / 'multilabel_emotions.csv')
        # Convert emotion strings to lists
        import ast
        if 'emotion_list' in multilabel_data.columns:
            # Handle if stored as string representation of list
            multilabel_data['emotion_list'] = multilabel_data['emotion_list'].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith('[') else x
            )
        else:
            multilabel_data['emotion_list'] = multilabel_data['emotions'].apply(lambda x: x.split(','))
        print(f"   Loaded {len(multilabel_data)} multi-label examples")
    else:
        print("   Multi-label dataset not found, creating from base data...")
        multilabel_data = create_multilabel_from_base(train_data)
        multilabel_data.to_csv(datasets_dir / 'multilabel_emotions.csv', index=False)
    
    # Load sarcasm data
    print("\n3. Loading sarcasm dataset...")
    if (datasets_dir / 'sarcasm_dataset.csv').exists():
        sarcasm_data = pd.read_csv(datasets_dir / 'sarcasm_dataset.csv')
        print(f"   Loaded {len(sarcasm_data)} sarcasm examples")
    else:
        print("   Sarcasm dataset not found, creating from base data...")
        sarcasm_data = create_sarcasm_from_base(train_data)
        sarcasm_data.to_csv(datasets_dir / 'sarcasm_dataset.csv', index=False)
    
    # Load emoji data
    print("\n4. Loading emoji dataset...")
    if (datasets_dir / 'emoji_dataset.csv').exists():
        emoji_data = pd.read_csv(datasets_dir / 'emoji_dataset.csv')
        print(f"   Loaded {len(emoji_data)} emoji examples")
    else:
        print("   Emoji dataset not found, creating from base data...")
        emoji_data = create_emoji_from_base(train_data)
        emoji_data.to_csv(datasets_dir / 'emoji_dataset.csv', index=False)
    
    # Load context data
    print("\n5. Loading context dataset...")
    if (datasets_dir / 'context_dataset.csv').exists():
        context_data = pd.read_csv(datasets_dir / 'context_dataset.csv')
        # Convert context string to list
        import ast
        context_data['context'] = context_data['context'].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )
        print(f"   Loaded {len(context_data)} context examples")
    else:
        print("   Context dataset not found, creating from base data...")
        context_data = create_context_from_base(train_data)
        context_data.to_csv(datasets_dir / 'context_dataset.csv', index=False)
    
    # Load intensity data
    print("\n6. Loading intensity dataset...")
    if (datasets_dir / 'intensity_dataset.csv').exists():
        intensity_data = pd.read_csv(datasets_dir / 'intensity_dataset.csv')
        print(f"   Loaded {len(intensity_data)} intensity examples")
    else:
        print("   Intensity dataset not found, creating from base data...")
        intensity_data = create_intensity_from_base(train_data)
        intensity_data.to_csv(datasets_dir / 'intensity_dataset.csv', index=False)
    
    return {
        'base': train_data,
        'multilabel': multilabel_data,
        'sarcasm': sarcasm_data,
        'emoji': emoji_data,
        'context': context_data,
        'intensity': intensity_data
    }

def create_multilabel_from_base(train_data):
    """Create multi-label examples from base data"""
    multilabel_data = []
    emotions = train_data['Emotion'].unique()
    
    # Create combinations
    for i, row1 in train_data.iterrows():
        if i >= 1000:  # Limit for speed
            break
        emotion1 = row1['Emotion']
        # Find another emotion
        other_emotions = train_data[train_data['Emotion'] != emotion1]
        if len(other_emotions) > 0:
            row2 = other_emotions.sample(1).iloc[0]
            emotion2 = row2['Emotion']
            
            # Combine texts and emotions
            combined_text = row1['Comment'] + ' ' + row2['Comment']
            multilabel_data.append({
                'text': combined_text,
                'emotions': f'{emotion1},{emotion2}',
                'emotion_list': [emotion1, emotion2]
            })
    
    return pd.DataFrame(multilabel_data)

def create_sarcasm_from_base(train_data):
    """Create sarcasm dataset from base data"""
    sarcasm_patterns = ['yeah right', 'sure', 'great', 'perfect', 'love', 'wonderful', 'amazing']
    sarcasm_data = []
    
    for idx, row in train_data.iterrows():
        text_lower = row['Comment'].lower()
        # Check if sarcastic (has positive words but negative emotion)
        is_sarcastic = (any(pattern in text_lower for pattern in sarcasm_patterns) and 
                       row['Emotion'] in ['anger', 'sadness', 'fear'])
        
        sarcasm_data.append({
            'text': row['Comment'],
            'sarcastic': 1 if is_sarcastic else 0,
            'emotion': row['Emotion']
        })
    
    return pd.DataFrame(sarcasm_data)

def create_emoji_from_base(train_data):
    """Create emoji dataset from base data"""
    emoji_map = {
        'joy': '😊',
        'sadness': '😢',
        'anger': '😠',
        'fear': '😨',
        'surprise': '😲',
        'love': '😍'
    }
    
    emoji_data = []
    for idx, row in train_data.iterrows():
        emotion = row['Emotion']
        if emotion in emoji_map:
            # With emoji
            emoji_data.append({
                'text': row['Comment'] + ' ' + emoji_map[emotion],
                'emotion': emotion,
                'has_emoji': 1,
                'emoji': emoji_map[emotion]
            })
            # Without emoji
            emoji_data.append({
                'text': row['Comment'],
                'emotion': emotion,
                'has_emoji': 0,
                'emoji': ''
            })
    
    return pd.DataFrame(emoji_data)

def create_context_from_base(train_data):
    """Create context dataset from base data"""
    context_data = []
    
    for i in range(len(train_data) - 1):
        context_data.append({
            'context': [train_data.iloc[i]['Comment']],
            'target_text': train_data.iloc[i+1]['Comment'],
            'target_emotion': train_data.iloc[i+1]['Emotion'],
            'context_emotions': [train_data.iloc[i]['Emotion']]
        })
    
    return pd.DataFrame(context_data)

def create_intensity_from_base(train_data):
    """Create intensity dataset from base data"""
    intensity_words = {
        'very': 0.3,
        'extremely': 0.5,
        'incredibly': 0.5,
        'really': 0.2,
        'so': 0.2,
        'quite': 0.1,
        'slightly': -0.2,
        'a bit': -0.2,
        'somewhat': -0.1
    }
    
    intensity_data = []
    for idx, row in train_data.iterrows():
        text = row['Comment'].lower()
        base_intensity = 0.5
        
        for word, adjustment in intensity_words.items():
            if word in text:
                base_intensity += adjustment
                break
        
        intensity = max(0.0, min(1.0, base_intensity))
        
        intensity_data.append({
            'text': row['Comment'],
            'emotion': row['Emotion'],
            'intensity': intensity
        })
    
    return pd.DataFrame(intensity_data)

def train_all_models():
    """Train all models"""
    print("\n" + "=" * 60)
    print("Training Enhanced Emotion Classification Models")
    print("=" * 60)
    
    # Load data
    data = load_and_prepare_data()
    
    # Initialize classifier
    classifier = EnhancedEmotionClassifier(vocab_size=10000, max_len=200, embedding_dim=128)
    
    # 1. Train Multi-label Model
    print("\n" + "=" * 60)
    print("Training Multi-label Emotion Classifier")
    print("=" * 60)
    
    multilabel_data = data['multilabel']
    # Ensure emotion_list is a list (not string)
    import ast
    if 'emotion_list' in multilabel_data.columns:
        multilabel_data['emotion_list'] = multilabel_data['emotion_list'].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith('[') else (x if isinstance(x, list) else x.split(','))
        )
    else:
        multilabel_data['emotion_list'] = multilabel_data['emotions'].apply(lambda x: x.split(','))
    
    X_ml, y_ml = classifier.prepare_multilabel_data(
        multilabel_data['text'].tolist(),
        multilabel_data['emotion_list'].tolist()
    )
    
    X_ml_train, X_ml_val, y_ml_train, y_ml_val = train_test_split(
        X_ml, y_ml, test_size=0.2, random_state=42
    )
    
    classifier.train_multilabel_model(
        X_ml_train, y_ml_train, X_ml_val, y_ml_val,
        epochs=20, batch_size=32  # Increased epochs for better accuracy
    )
    
    # 2. Train Intensity Model
    print("\n" + "=" * 60)
    print("Training Emotion Intensity Model")
    print("=" * 60)
    
    intensity_data = data['intensity']
    X_int, y_int = classifier.prepare_intensity_data(
        intensity_data['text'].tolist(),
        intensity_data['emotion'].tolist(),
        intensity_data['intensity'].tolist()
    )
    
    X_int_train, X_int_val, y_int_train, y_int_val = train_test_split(
        X_int, y_int, test_size=0.2, random_state=42
    )
    
    classifier.train_intensity_model(
        X_int_train, y_int_train, X_int_val, y_int_val,
        epochs=20, batch_size=32  # Increased epochs for better accuracy
    )
    
    # 3. Train Sarcasm Model
    print("\n" + "=" * 60)
    print("Training Sarcasm Detection Model")
    print("=" * 60)
    
    sarcasm_data = data['sarcasm']
    X_sar, y_sar = classifier.prepare_sarcasm_data(
        sarcasm_data['text'].tolist(),
        sarcasm_data['sarcastic'].tolist()
    )
    
    X_sar_train, X_sar_val, y_sar_train, y_sar_val = train_test_split(
        X_sar, y_sar, test_size=0.2, random_state=42
    )
    
    classifier.train_sarcasm_model(
        X_sar_train, y_sar_train, X_sar_val, y_sar_val,
        epochs=20, batch_size=32  # Increased epochs for better accuracy
    )
    
    # 4. Train Context Model
    print("\n" + "=" * 60)
    print("Training Context-Aware Model")
    print("=" * 60)
    
    context_data = data['context']
    # Use more data for better accuracy (increased from 5000 to 10000)
    context_data = context_data.head(10000)
    
    # Parse context from string to list if needed
    import ast
    context_lists = []
    for ctx in context_data['context'].tolist():
        if isinstance(ctx, str):
            try:
                parsed = ast.literal_eval(ctx)
                context_lists.append(parsed if isinstance(parsed, list) else [parsed])
            except:
                context_lists.append([ctx])
        elif isinstance(ctx, list):
            context_lists.append(ctx)
        else:
            context_lists.append([str(ctx)])
    
    X_ctx, y_ctx, le = classifier.prepare_context_data(
        context_lists,
        context_data['target_text'].tolist(),
        context_data['target_emotion'].tolist()
    )
    
    # X_ctx is a list [X_context, X_target], need to split each separately
    X_context, X_target = X_ctx[0], X_ctx[1]
    
    X_context_train, X_context_val, X_target_train, X_target_val, y_ctx_train, y_ctx_val = train_test_split(
        X_context, X_target, y_ctx, test_size=0.2, random_state=42
    )
    
    classifier.train_context_model(
        [X_context_train, X_target_train], y_ctx_train,
        [X_context_val, X_target_val], y_ctx_val,
        epochs=20, batch_size=32  # Increased epochs for better training
    )
    
    # Save models
    print("\n" + "=" * 60)
    print("Saving Models")
    print("=" * 60)
    classifier.save_models('models')
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    
    return classifier

if __name__ == "__main__":
    # Create models directory
    Path("models").mkdir(exist_ok=True)
    
    # Train all models
    classifier = train_all_models()
    
    # Test predictions
    print("\n" + "=" * 60)
    print("Testing Predictions")
    print("=" * 60)
    
    test_texts = [
        "I'm so happy and excited! 😊",
        "It's fine.",  # Context-dependent
        "Oh great, another Monday! 😒",  # Sarcastic
        "I feel sad and disappointed",
        "I love you so much! ❤️",
        "Yeah right, that's exactly what I wanted to hear."
    ]
    
    for text in test_texts:
        print(f"\nText: {text}")
        result = classifier.predict_emotions(text)
        print(f"Emotions: {result.get('emotions', [])}")
        print(f"Intensities: {result.get('intensities', {})}")
        print(f"Is Sarcastic: {result.get('is_sarcastic', False)}")
        print(f"Has Emoji: {result['metadata']['has_emoji']}")
        print(f"Has Slang: {result['metadata']['has_slang']}")

