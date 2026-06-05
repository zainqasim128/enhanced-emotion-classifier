"""
Enhanced Emotion Classification System with Novelty Features:
1. Multi-label emotion classification
2. Emotion intensity detection
3. Sarcasm detection
4. Slang detection
5. Emoji-aware processing
6. Context-aware emotion detection
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Deep Learning
import tensorflow as tf
try:
    # Try tensorflow.keras first (for older TF versions)
    from tensorflow.keras.models import Model, Sequential
    from tensorflow.keras.layers import (
        Embedding, LSTM, Dense, Dropout, Bidirectional, 
        Input, Concatenate, GlobalMaxPooling1D, Attention,
        MultiHeadAttention, LayerNormalization, Add, Multiply
    )
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.optimizers import Adam
except ImportError:
    # Fall back to standalone keras (for TF 2.16+)
    from keras.models import Model, Sequential
    from keras.layers import (
        Embedding, LSTM, Dense, Dropout, Bidirectional, 
        Input, Concatenate, GlobalMaxPooling1D, Attention,
        MultiHeadAttention, LayerNormalization, Add, Multiply
    )
    from keras.preprocessing.text import Tokenizer
    from keras.preprocessing.sequence import pad_sequences
    from keras.callbacks import EarlyStopping, ModelCheckpoint
    from keras.optimizers import Adam

# ML
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (
    accuracy_score, classification_report, 
    hamming_loss, jaccard_score, f1_score
)

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import emoji

# Download NLTK data
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
except:
    pass

class EmojiProcessor:
    """Process and extract emoji features"""
    
    def __init__(self):
        self.emoji_emotion_map = {
            'joy': ['😊', '😄', '😃', '😁', '😆', '😂', '🤣', '😍', '🥰', '😎', '🤗'],
            'sadness': ['😢', '😭', '😔', '😞', '😟', '😕', '🙁', '☹️', '😣', '😖'],
            'anger': ['😠', '😡', '🤬', '😤', '💢', '🔥', '👿'],
            'fear': ['😨', '😰', '😱', '😳', '😖', '😟'],
            'surprise': ['😲', '😮', '😯', '🤯', '😱', '😵'],
            'love': ['😍', '🥰', '😘', '💕', '💖', '💗', '❤️', '💝', '💘']
        }
    
    def extract_emojis(self, text):
        """Extract emojis from text"""
        return [char for char in text if char in emoji.EMOJI_DATA]
    
    def get_emoji_emotions(self, text):
        """Get emotions associated with emojis in text"""
        emojis = self.extract_emojis(text)
        emotions = []
        for emoji_char in emojis:
            # Check both with and without variation selector
            emoji_variants = [emoji_char, emoji_char + '\ufe0f', emoji_char.replace('\ufe0f', '')]
            for emotion, emoji_list in self.emoji_emotion_map.items():
                # Check if any variant matches
                if any(variant in emoji_list for variant in emoji_variants):
                    emotions.append(emotion)
                    break
        return list(set(emotions))
    
    def has_emoji(self, text):
        """Check if text contains emojis"""
        return len(self.extract_emojis(text)) > 0
    
    def emoji_to_text(self, text):
        """Convert emojis to text representation"""
        return emoji.demojize(text)

class SlangDetector:
    """Detect and handle slang words"""
    
    def __init__(self):
        self.slang_dict = {
            'lol': 'laugh out loud',
            'omg': 'oh my god',
            'wtf': 'what the',
            'btw': 'by the way',
            'imo': 'in my opinion',
            'tbh': 'to be honest',
            'idk': "i don't know",
            'smh': 'shaking my head',
            'fml': 'f*** my life',
            'yolo': 'you only live once',
            'fomo': 'fear of missing out',
            'lit': 'exciting',
            'savage': 'harsh',
            'salty': 'bitter',
            'ghosted': 'ignored',
            'flex': 'show off',
            'lowkey': 'secretly',
            'highkey': 'obviously',
            'stan': 'fan',
            'ship': 'support relationship'
        }
    
    def detect_slang(self, text):
        """Detect if text contains slang"""
        text_lower = text.lower()
        slang_found = []
        for slang, meaning in self.slang_dict.items():
            if slang in text_lower:
                slang_found.append(slang)
        return len(slang_found) > 0, slang_found
    
    def expand_slang(self, text):
        """Expand slang words to their meanings"""
        words = text.lower().split()
        expanded = []
        for word in words:
            if word in self.slang_dict:
                expanded.append(self.slang_dict[word])
            else:
                expanded.append(word)
        return ' '.join(expanded)

class TextPreprocessor:
    """Comprehensive text preprocessing"""
    
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stopwords = set(stopwords.words('english'))
        self.emoji_processor = EmojiProcessor()
        self.slang_detector = SlangDetector()
    
    def clean_text(self, text, remove_emoji=False, expand_slang=False):
        """Clean and preprocess text"""
        # Preserve emojis initially
        emojis = self.emoji_processor.extract_emojis(text)
        
        # Remove emojis if requested
        if remove_emoji:
            text = self.emoji_processor.emoji_to_text(text)
        else:
            # Keep emojis but convert to text representation for processing
            text = self.emoji_processor.emoji_to_text(text)
        
        # Expand slang if requested
        if expand_slang:
            text = self.slang_detector.expand_slang(text)
        
        # Basic cleaning
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = text.lower()
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def preprocess(self, text, preserve_emoji_info=True):
        """Full preprocessing pipeline"""
        has_emoji = self.emoji_processor.has_emoji(text)
        emoji_emotions = self.emoji_processor.get_emoji_emotions(text)
        has_slang, slang_words = self.slang_detector.detect_slang(text)
        
        cleaned = self.clean_text(text, remove_emoji=False, expand_slang=False)
        
        metadata = {
            'has_emoji': has_emoji,
            'emoji_emotions': emoji_emotions,
            'has_slang': has_slang,
            'slang_words': slang_words,
            'original_text': text
        }
        
        return cleaned, metadata

class EnhancedEmotionClassifier:
    """Main classifier with all novelty features"""
    
    def __init__(self, vocab_size=10000, max_len=200, embedding_dim=128):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        
        self.preprocessor = TextPreprocessor()
        self.tokenizer = Tokenizer(num_words=vocab_size, oov_token='<OOV>')
        self.mlb = MultiLabelBinarizer()
        
        self.emotions = ['anger', 'fear', 'joy', 'love', 'sadness', 'surprise']
        self.models = {}
        
    def build_multilabel_model(self):
        """Build enhanced multi-label emotion classification model"""
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim * 2, input_length=self.max_len),
            Dropout(0.3),
            Bidirectional(LSTM(128, return_sequences=True)),
            Dropout(0.3),
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.2),
            Bidirectional(LSTM(32)),
            Dropout(0.3),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dropout(0.2),
            Dense(len(self.emotions), activation='sigmoid')  # Sigmoid for multi-label
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),  # Lower learning rate for better convergence
            loss='binary_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        return model
    
    def build_intensity_model(self):
        """Build enhanced emotion intensity regression model"""
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim * 2, input_length=self.max_len),
            Dropout(0.3),
            Bidirectional(LSTM(128, return_sequences=True)),
            Dropout(0.3),
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.2),
            Bidirectional(LSTM(32)),
            Dropout(0.3),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dropout(0.2),
            Dense(len(self.emotions), activation='sigmoid')  # Intensity per emotion
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def build_sarcasm_model(self):
        """Build enhanced sarcasm detection model"""
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim * 2, input_length=self.max_len),
            Dropout(0.3),
            Bidirectional(LSTM(128, return_sequences=True)),
            Dropout(0.3),
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.2),
            Bidirectional(LSTM(32)),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')  # Binary: sarcastic or not
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def build_context_model(self):
        """Build enhanced context-aware model with attention mechanism"""
        # Input for context (previous sentences)
        context_input = Input(shape=(self.max_len,), name='context')
        target_input = Input(shape=(self.max_len,), name='target')
        
        # Shared embedding with higher dimension for better representation
        embedding = Embedding(self.vocab_size, self.embedding_dim * 2)
        
        context_emb = embedding(context_input)
        target_emb = embedding(target_input)
        
        # Enhanced context processing with multiple LSTM layers
        context_lstm1 = Bidirectional(LSTM(128, return_sequences=True))(context_emb)
        context_lstm1 = Dropout(0.2)(context_lstm1)
        context_lstm2 = Bidirectional(LSTM(64, return_sequences=True))(context_lstm1)
        context_pool = GlobalMaxPooling1D()(context_lstm2)
        context_dense = Dense(128, activation='relu')(context_pool)
        context_dense = Dropout(0.3)(context_dense)
        
        # Enhanced target processing
        target_lstm1 = Bidirectional(LSTM(128, return_sequences=True))(target_emb)
        target_lstm1 = Dropout(0.2)(target_lstm1)
        target_lstm2 = Bidirectional(LSTM(64, return_sequences=True))(target_lstm1)
        target_pool = GlobalMaxPooling1D()(target_lstm2)
        target_dense = Dense(128, activation='relu')(target_pool)
        target_dense = Dropout(0.3)(target_dense)
        
        # Attention-like mechanism: compute similarity between context and target
        # Compute attention weights from combined features
        attention_input = Concatenate()([context_dense, target_dense])
        attention_weights = Dense(128, activation='tanh')(attention_input)
        attention_weights = Dense(128, activation='sigmoid')(attention_weights)
        
        # Apply attention to context (element-wise multiplication)
        # Reshape attention to match context_dense shape
        context_weighted = Multiply()([context_dense, attention_weights])
        
        # Combine weighted context and target
        combined = Concatenate()([context_weighted, target_dense])
        
        # Deeper network for better feature extraction
        combined = Dense(256, activation='relu')(combined)
        combined = Dropout(0.4)(combined)
        combined = Dense(128, activation='relu')(combined)
        combined = Dropout(0.3)(combined)
        combined = Dense(64, activation='relu')(combined)
        combined = Dropout(0.2)(combined)
        
        # Output
        output = Dense(len(self.emotions), activation='softmax')(combined)
        
        model = Model(inputs=[context_input, target_input], outputs=output)
        model.compile(
            optimizer=Adam(learning_rate=0.0005),  # Lower learning rate for better convergence
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        return model
    
    def prepare_multilabel_data(self, texts, emotion_lists):
        """Prepare data for multi-label classification"""
        processed_texts = []
        for text in texts:
            cleaned, _ = self.preprocessor.preprocess(text)
            processed_texts.append(cleaned)
        
        # Fit tokenizer
        self.tokenizer.fit_on_texts(processed_texts)
        sequences = self.tokenizer.texts_to_sequences(processed_texts)
        X = pad_sequences(sequences, maxlen=self.max_len, padding='post')
        
        # Prepare multi-label targets
        y = self.mlb.fit_transform(emotion_lists)
        
        return X, y
    
    def prepare_intensity_data(self, texts, emotions, intensities):
        """Prepare data for intensity prediction"""
        processed_texts = []
        for text in texts:
            cleaned, _ = self.preprocessor.preprocess(text)
            processed_texts.append(cleaned)
        
        sequences = self.tokenizer.texts_to_sequences(processed_texts)
        X = pad_sequences(sequences, maxlen=self.max_len, padding='post')
        
        # Create intensity matrix (one per emotion)
        y = np.zeros((len(texts), len(self.emotions)))
        for i, (emotion, intensity) in enumerate(zip(emotions, intensities)):
            if emotion in self.emotions:
                emotion_idx = self.emotions.index(emotion)
                y[i, emotion_idx] = intensity
        
        return X, y
    
    def prepare_sarcasm_data(self, texts, sarcasm_labels):
        """Prepare data for sarcasm detection"""
        processed_texts = []
        for text in texts:
            cleaned, _ = self.preprocessor.preprocess(text)
            processed_texts.append(cleaned)
        
        sequences = self.tokenizer.texts_to_sequences(processed_texts)
        X = pad_sequences(sequences, maxlen=self.max_len, padding='post')
        y = np.array(sarcasm_labels)
        
        return X, y
    
    def prepare_context_data(self, contexts, targets, emotions):
        """Prepare data for context-aware classification"""
        processed_contexts = []
        processed_targets = []
        
        for context_list, target in zip(contexts, targets):
            # Handle context_list - ensure it's a list
            if isinstance(context_list, str):
                # If it's a string, try to parse it or use as single item
                import ast
                try:
                    context_list = ast.literal_eval(context_list)
                except:
                    context_list = [context_list]
            
            if not isinstance(context_list, list):
                context_list = [str(context_list)]
            
            # Process context (join multiple sentences)
            context_text = ' '.join([str(c) for c in context_list])
            cleaned_context, _ = self.preprocessor.preprocess(context_text)
            processed_contexts.append(cleaned_context)
            
            # Process target
            if target is None or (isinstance(target, float) and pd.isna(target)):
                target = ""
            cleaned_target, _ = self.preprocessor.preprocess(str(target))
            processed_targets.append(cleaned_target)
        
        # Ensure tokenizer is fitted (if not already)
        if not hasattr(self.tokenizer, 'word_index') or len(self.tokenizer.word_index) == 0:
            all_texts = processed_contexts + processed_targets
            self.tokenizer.fit_on_texts(all_texts)
        
        # Tokenize
        context_sequences = self.tokenizer.texts_to_sequences(processed_contexts)
        target_sequences = self.tokenizer.texts_to_sequences(processed_targets)
        
        X_context = pad_sequences(context_sequences, maxlen=self.max_len, padding='post')
        X_target = pad_sequences(target_sequences, maxlen=self.max_len, padding='post')
        
        # Encode emotions
        from sklearn.preprocessing import LabelEncoder
        try:
            from tensorflow.keras.utils import to_categorical
        except ImportError:
            from keras.utils import to_categorical
        le = LabelEncoder()
        y = to_categorical(le.fit_transform(emotions), num_classes=len(self.emotions))
        
        return [X_context, X_target], y, le
    
    def train_multilabel_model(self, X_train, y_train, X_val, y_val, epochs=20, batch_size=32):
        """Train multi-label emotion classifier"""
        print("Training multi-label emotion classifier...")
        model = self.build_multilabel_model()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            ModelCheckpoint('models/multilabel_model.keras', save_best_only=True)
        ]
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.models['multilabel'] = model
        return history
    
    def train_intensity_model(self, X_train, y_train, X_val, y_val, epochs=20, batch_size=32):
        """Train emotion intensity model"""
        print("Training emotion intensity model...")
        model = self.build_intensity_model()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            ModelCheckpoint('models/intensity_model.keras', save_best_only=True)
        ]
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.models['intensity'] = model
        return history
    
    def train_sarcasm_model(self, X_train, y_train, X_val, y_val, epochs=20, batch_size=32):
        """Train sarcasm detection model"""
        print("Training sarcasm detection model...")
        model = self.build_sarcasm_model()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            ModelCheckpoint('models/sarcasm_model.keras', save_best_only=True)
        ]
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.models['sarcasm'] = model
        return history
    
    def train_context_model(self, X_train, y_train, X_val, y_val, epochs=20, batch_size=32):
        """Train context-aware model"""
        print("Training context-aware model...")
        model = self.build_context_model()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            ModelCheckpoint('models/context_model.keras', save_best_only=True)
        ]
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.models['context'] = model
        return history
    
    def predict_emotions(self, text, threshold=0.3, use_context=None, top_k=3):
        """Predict emotions with all features - improved logic"""
        # Preprocess
        cleaned, metadata = self.preprocessor.preprocess(text)
        
        # Tokenize
        sequence = self.tokenizer.texts_to_sequences([cleaned])
        X = pad_sequences(sequence, maxlen=self.max_len, padding='post')
        
        results = {
            'text': text,
            'metadata': metadata
        }
        
        # Keyword-based emotion hints (fallback/boost)
        emotion_keywords = {
            'joy': ['happy', 'excited', 'glad', 'joyful', 'cheerful', 'delighted', 'pleased', 'thrilled', 'ecstatic', 'elated', 'great', 'wonderful', 'fantastic', 'amazing', 'awesome', 'brilliant'],
            'sadness': ['sad', 'depressed', 'unhappy', 'miserable', 'sorrowful', 'down', 'upset', 'disappointed', 'gloomy', 'lonely', 'hopeless', 'sorrow'],
            'anger': ['angry', 'mad', 'furious', 'annoyed', 'irritated', 'frustrated', 'rage', 'outraged', 'livid', 'hate', 'disgusted'],
            'fear': ['afraid', 'scared', 'frightened', 'terrified', 'worried', 'anxious', 'nervous', 'panic', 'fear', 'dread'],
            'surprise': ['surprised', 'shocked', 'amazed', 'astonished', 'wow', 'unexpected', 'incredible', 'surprise'],
            'love': ['love', 'adore', 'cherish', 'affection', 'fond', 'caring', 'sweet', 'romantic', 'beloved', 'dear']
        }
        
        # Check for keyword matches
        text_lower = text.lower()
        keyword_scores = {emotion: 0.0 for emotion in self.emotions}
        strong_keyword_matches = []  # Track very strong matches
        
        # Very strong emotion indicators (should override model predictions)
        very_strong_indicators = {
            'joy': ['thrilled', 'happy', 'excited', 'joyful', 'delighted', 'ecstatic'],
            'sadness': ['sad', 'depressed', 'disappointed', 'miserable'],
            'anger': ['angry', 'furious', 'mad', 'rage', 'hate'],
            'fear': ['scared', 'afraid', 'terrified', 'worried', 'anxious'],
            'surprise': ['surprised', 'shocked', 'amazed', 'astonished'],
            'love': ['love', 'adore', 'cherish']
        }
        
        for emotion, keywords in emotion_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    # Check if it's a very strong indicator
                    if keyword in very_strong_indicators.get(emotion, []):
                        keyword_scores[emotion] += 0.5  # Very strong boost
                        strong_keyword_matches.append(emotion)
                    else:
                        keyword_scores[emotion] += 0.3  # Regular boost
                    break  # Only count once per emotion
        
        # Multi-label prediction
        if 'multilabel' in self.models:
            multilabel_pred = self.models['multilabel'].predict(X, verbose=0)[0]
            
            # Boost scores based on emoji emotions (very strong boost)
            emoji_boost_applied = False
            if metadata.get('has_emoji') and metadata.get('emoji_emotions'):
                for emoji_emotion in metadata['emoji_emotions']:
                    if emoji_emotion in self.emotions:
                        idx = self.emotions.index(emoji_emotion)
                        multilabel_pred[idx] = min(1.0, multilabel_pred[idx] + 0.6)  # Very strong boost for emoji emotions
                        emoji_boost_applied = True
            
            # Add keyword boosts
            for i, emotion in enumerate(self.emotions):
                multilabel_pred[i] = min(1.0, multilabel_pred[i] + keyword_scores[emotion])
            
            # Early sarcasm detection (before emotion selection)
            sarcasm_detected = False
            sarcasm_score = 0.0
            
            if 'sarcasm' in self.models:
                sarcasm_pred = self.models['sarcasm'].predict(X, verbose=0)[0][0]
                sarcasm_score = float(sarcasm_pred)
                # Lower threshold for borderline cases (0.45 instead of 0.5)
                sarcasm_detected = sarcasm_pred >= 0.45
            
            # Enhanced pattern-based sarcasm detection
            # Positive words/phrases that are often sarcastic
            sarcasm_phrases = ['yeah right', 'sure thing', 'can\'t wait', 'just what i', 
                             'exactly what i', 'that\'s great', 'how wonderful']
            sarcasm_patterns = ['sure', 'great', 'perfect', 'wonderful', 'amazing', 
                              'lovely', 'fantastic', 'love', 'adore', 'enjoy']
            
            # Check for sarcasm phrases first (multi-word patterns)
            has_sarcasm_phrase = any(phrase in text_lower for phrase in sarcasm_phrases)
            has_positive_word = any(pattern in text_lower for pattern in sarcasm_patterns)
            
            # Negative context words/phrases
            negative_words = ['another', 'again', 'still', 'yet', 'broke', 'down', 'monday', 
                            'problem', 'issue', 'wrong', 'waiting', 'hours', 'line', 'needed',
                            'boring', 'terrible', 'awful', 'horrible', 'worst', 'hate', 
                            'disappointed', 'frustrated', 'annoyed']
            
            # Negative activities/contexts
            negative_activities = ['waiting in line', 'standing in line', 'waiting for', 
                                 'broke down', 'crashed', 'failed', 'lost', 'missed']
            
            has_negative_word = any(word in text_lower for word in negative_words)
            has_negative_activity = any(activity in text_lower for activity in negative_activities)
            
            # Special case: "love" + negative activity = sarcasm
            love_sarcasm = ('love' in text_lower or 'adore' in text_lower) and \
                          (has_negative_word or has_negative_activity)
            
            # Pattern-based sarcasm: 
            # 1. Sarcasm phrases (always sarcastic)
            # 2. Positive word + negative context
            # 3. Love + negative activity
            pattern_sarcasm = has_sarcasm_phrase or \
                            (has_positive_word and (has_negative_word or has_negative_activity)) or \
                            love_sarcasm
            
            # Use pattern-based if model didn't detect it but pattern suggests it
            # OR if model score is borderline (0.4-0.5) and pattern matches
            if (not sarcasm_detected and pattern_sarcasm) or (0.4 <= sarcasm_score < 0.5 and pattern_sarcasm):
                sarcasm_detected = True
                sarcasm_score = max(sarcasm_score, 0.75)  # High confidence for pattern match
            
            # If sarcastic, boost anger and sadness BEFORE emotion selection
            # Also suppress positive emotions (joy, love) if they're from sarcasm
            if sarcasm_detected:
                for emotion in ['anger', 'sadness']:
                    if emotion in self.emotions:
                        idx = self.emotions.index(emotion)
                        multilabel_pred[idx] = min(1.0, multilabel_pred[idx] + 0.5)  # Strong boost for sarcasm
                
                # Suppress positive emotions if they're from sarcastic context
                # (e.g., "I love waiting" should not show love as primary emotion)
                if love_sarcasm or has_sarcasm_phrase:
                    for emotion in ['joy', 'love']:
                        if emotion in self.emotions:
                            idx = self.emotions.index(emotion)
                            # Reduce but don't eliminate (might be multi-label)
                            multilabel_pred[idx] = max(0.1, multilabel_pred[idx] * 0.3)
            
            # Rule-based override: If strong keyword/emoji match, prioritize it strongly
            if strong_keyword_matches or (metadata.get('has_emoji') and metadata.get('emoji_emotions')):
                override_emotions = []
                if strong_keyword_matches:
                    override_emotions.extend(strong_keyword_matches)
                if metadata.get('emoji_emotions'):
                    override_emotions.extend(metadata['emoji_emotions'])
                
                # Very strong boost for override emotions (should override model)
                for emotion in set(override_emotions):
                    if emotion in self.emotions:
                        idx = self.emotions.index(emotion)
                        multilabel_pred[idx] = min(1.0, multilabel_pred[idx] + 0.6)  # Very strong override
            
            # Use adaptive thresholding - select top-k emotions or those above threshold
            emotion_scores = {emotion: float(multilabel_pred[i]) 
                            for i, emotion in enumerate(self.emotions)}
            
            # Sort by score
            sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)
            
            # Select emotions: prioritize strong matches, then top scores
            # BUT: If sarcastic, prioritize anger/sadness over positive emotions
            emotions = []
            
            # If sarcastic, prioritize anger and sadness
            if sarcasm_detected:
                for emotion in ['anger', 'sadness']:
                    if emotion in emotion_scores and emotion_scores[emotion] >= threshold:
                        emotions.append(emotion)
            
            # Then add strong keyword/emoji matches (unless sarcastic and it's a positive emotion)
            if strong_keyword_matches or (metadata.get('has_emoji') and metadata.get('emoji_emotions')):
                priority_emotions = set()
                if strong_keyword_matches:
                    priority_emotions.update(strong_keyword_matches)
                if metadata.get('emoji_emotions'):
                    priority_emotions.update(metadata['emoji_emotions'])
                
                # Add priority emotions if they're in top scores
                # But skip positive emotions if sarcastic (unless they're very high)
                for emotion in priority_emotions:
                    if emotion in emotion_scores and emotion_scores[emotion] >= threshold:
                        if sarcasm_detected and emotion in ['joy', 'love']:
                            # Only include if score is very high (genuine positive despite sarcasm)
                            if emotion_scores[emotion] >= 0.8:
                                emotions.append(emotion)
                        else:
                            emotions.append(emotion)
            
            # Then add top emotion if not already included
            if sorted_emotions:
                top_emotion, top_score = sorted_emotions[0]
                if top_emotion not in emotions:
                    emotions.append(top_emotion)
                
                # Add others that are above threshold and within top-k
                for emotion, score in sorted_emotions[1:top_k]:
                    if emotion not in emotions and score >= threshold and score >= top_score * 0.75:
                        emotions.append(emotion)
            
            # Remove duplicates and limit to top_k
            emotions = list(dict.fromkeys(emotions))[:top_k]
            
            # Final sort by score (highest first) for better ordering
            if emotions:
                emotions = sorted(emotions, key=lambda e: emotion_scores.get(e, 0), reverse=True)[:top_k]
            
            results['emotions'] = emotions
            results['emotion_scores'] = emotion_scores
        
        # If model not available, use keyword-based fallback
        else:
            # Use keyword scores and emoji emotions
            final_scores = keyword_scores.copy()
            
            if metadata.get('has_emoji') and metadata.get('emoji_emotions'):
                for emoji_emotion in metadata['emoji_emotions']:
                    if emoji_emotion in final_scores:
                        final_scores[emoji_emotion] += 0.7  # Strong emoji boost
            
            sorted_emotions = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
            # Always include top emotion, plus others with significant scores
            emotions = []
            if sorted_emotions and sorted_emotions[0][1] > 0:
                emotions.append(sorted_emotions[0][0])
                for emotion, score in sorted_emotions[1:top_k]:
                    if score > 0.3:  # Significant keyword match
                        emotions.append(emotion)
            
            if not emotions:
                emotions = ['joy']  # Default fallback
            
            results['emotions'] = emotions
            results['emotion_scores'] = final_scores
        
        # Intensity prediction
        if 'intensity' in self.models:
            intensity_pred = self.models['intensity'].predict(X, verbose=0)[0]
            results['intensities'] = {emotion: float(intensity_pred[i]) 
                                     for i, emotion in enumerate(self.emotions)}
        else:
            # Fallback: estimate intensity from keywords
            intensity_words = {
                'very': 0.3, 'extremely': 0.5, 'incredibly': 0.5, 'really': 0.2,
                'so': 0.2, 'quite': 0.1, 'slightly': -0.2, 'a bit': -0.2
            }
            base_intensity = 0.5
            for word, adj in intensity_words.items():
                if word in text_lower:
                    base_intensity += adj
                    break
            base_intensity = max(0.0, min(1.0, base_intensity))
            
            # Assign intensity to detected emotions
            results['intensities'] = {
                emotion: base_intensity if emotion in results['emotions'] else 0.1
                for emotion in self.emotions
            }
        
        # Store sarcasm results (already detected earlier if multilabel model exists)
        if 'multilabel' not in self.models:
            # Sarcasm detection for fallback case
            sarcasm_patterns = ['yeah right', 'sure', 'great', 'perfect', 'wonderful', 'amazing', 
                              'lovely', 'love', 'adore', 'enjoy', 'just what i']
            negative_words = ['another', 'again', 'still', 'yet', 'broke', 'down', 'waiting', 
                            'hours', 'line', 'needed', 'monday']
            negative_activities = ['waiting in line', 'broke down', 'standing in line']
            
            has_positive_word = any(pattern in text_lower for pattern in sarcasm_patterns)
            has_negative_word = any(word in text_lower for word in negative_words)
            has_negative_activity = any(activity in text_lower for activity in negative_activities)
            love_sarcasm = ('love' in text_lower or 'adore' in text_lower) and \
                          (has_negative_word or has_negative_activity)
            
            sarcasm_detected = (has_positive_word and (has_negative_word or has_negative_activity)) or love_sarcasm
            results['is_sarcastic'] = sarcasm_detected
            results['sarcasm_score'] = 0.8 if sarcasm_detected else 0.2
        else:
            # Sarcasm was already detected earlier, just store results
            results['is_sarcastic'] = sarcasm_detected
            results['sarcasm_score'] = sarcasm_score if sarcasm_detected else (sarcasm_score if sarcasm_score > 0 else 0.2)
        
        # Context-aware prediction if context provided
        if use_context and 'context' in self.models:
            context_text = ' '.join(use_context)
            context_cleaned, _ = self.preprocessor.preprocess(context_text)
            context_seq = self.tokenizer.texts_to_sequences([context_cleaned])
            X_context = pad_sequences(context_seq, maxlen=self.max_len, padding='post')
            
            context_pred = self.models['context'].predict([X_context, X], verbose=0)[0]
            context_emotion = self.emotions[np.argmax(context_pred)]
            results['context_emotion'] = context_emotion
            results['context_confidence'] = float(np.max(context_pred))
        
        return results
    
    def save_models(self, path='models'):
        """Save all models and tokenizers"""
        Path(path).mkdir(exist_ok=True)
        
        # Save tokenizer
        with open(f'{path}/tokenizer.pkl', 'wb') as f:
            pickle.dump(self.tokenizer, f)
        
        # Save multi-label binarizer
        with open(f'{path}/mlb.pkl', 'wb') as f:
            pickle.dump(self.mlb, f)
        
        # Save models
        for name, model in self.models.items():
            model.save(f'{path}/{name}_model.keras')
        
        print(f"Models saved to {path}/")
    
    def load_models(self, path='models'):
        """Load all models and tokenizers"""
        # Load tokenizer
        with open(f'{path}/tokenizer.pkl', 'rb') as f:
            self.tokenizer = pickle.load(f)
        
        # Load multi-label binarizer
        with open(f'{path}/mlb.pkl', 'rb') as f:
            self.mlb = pickle.load(f)
        
        # Load models
        model_files = {
            'multilabel': f'{path}/multilabel_model.keras',
            'intensity': f'{path}/intensity_model.keras',
            'sarcasm': f'{path}/sarcasm_model.keras',
            'context': f'{path}/context_model.keras'
        }
        
        for name, filepath in model_files.items():
            if os.path.exists(filepath):
                try:
                    self.models[name] = tf.keras.models.load_model(filepath)
                except:
                    from keras.models import load_model
                    self.models[name] = load_model(filepath)
        
        print(f"Models loaded from {path}/")

