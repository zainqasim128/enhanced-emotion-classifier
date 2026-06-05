# Enhanced Emotion Classification System

A deep learning project that classifies emotions in text with six advanced features: multi-label detection, intensity scoring, sarcasm detection, slang handling, emoji awareness, and context-aware analysis. Built with TensorFlow/Keras and served through a Flask web application.

---

## Features

| Feature | Description |
|---|---|
| **Multi-label Classification** | Detects multiple simultaneous emotions (e.g., "I'm happy but nervous" → joy, fear) |
| **Emotion Intensity** | Scores each emotion's strength from 0.0 to 1.0 |
| **Sarcasm Detection** | Identifies sarcastic statements using a hybrid pattern + deep learning approach |
| **Slang Detection** | Recognises and processes modern informal language (e.g., "That's lit!") |
| **Emoji-Aware Processing** | Maps emojis to their emotional meaning (e.g., 😊 → joy) |
| **Context-Aware Detection** | Uses surrounding sentences as context to resolve ambiguous statements |

Emotions covered: `anger`, `fear`, `joy`, `love`, `sadness`, `surprise`

---

## Project Structure

```
project dl/
├── app.py                        # Flask web server and REST API
├── enhanced_emotion_classifier.py # Core classifier with all six features
├── train_enhanced_model.py        # Training script for all four models
├── evaluate_models.py             # Evaluation metrics and visualisation
├── demo_predictions.py            # CLI demo of all features
├── requirements.txt
├── train.txt                      # Base dataset (~16,000 labelled examples)
├── datasets/
│   ├── multilabel_emotions.csv
│   ├── sarcasm_dataset.csv
│   ├── emoji_dataset.csv
│   ├── context_dataset.csv
│   └── intensity_dataset.csv
├── models/                        # Saved Keras models (generated after training)
│   ├── multilabel_model.keras
│   ├── intensity_model.keras
│   ├── sarcasm_model.keras
│   ├── context_model.keras
│   ├── tokenizer.pkl
│   └── mlb.pkl
├── templates/index.html           # Web UI
├── static/css/style.css
├── static/js/main.js
└── evaluation_results/            # Charts and metric plots
```

---

## Model Architectures

**Multi-label model** — Embedding (256-dim) → 3× Bidirectional LSTM → Dense → Sigmoid output (independent probability per emotion)

**Intensity model** — Same structure as multi-label, output is a continuous 0.0–1.0 regression value

**Sarcasm model** — Embedding → 3× Bidirectional LSTM → Binary sigmoid output

**Context-aware model** — Dual inputs (context + target sentence), each through 2 LSTM layers, merged with an attention mechanism → Dense → Softmax

---

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the models

```bash
python train_enhanced_model.py
```

This trains all four models and saves them to the `models/` folder.

### 3. Run the web application

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in a browser.

### 4. (Optional) Run the CLI demo

```bash
python demo_predictions.py
```

### 5. (Optional) Evaluate models

```bash
python evaluate_models.py
```

Generates accuracy/F1/MAE charts and saves them to `evaluation_results/`.

---

## API

`POST /predict`

```json
{
  "text": "Oh great, another Monday!",
  "context": "I hate Mondays. This week has been terrible."
}
```

Response:

```json
{
  "success": true,
  "emotions": ["sadness", "anger"],
  "emotion_scores": { "sadness": 0.82, "anger": 0.61 },
  "intensities": { "sadness": 0.75, "anger": 0.55 },
  "is_sarcastic": true,
  "sarcasm_score": 0.91,
  "has_emoji": false,
  "emoji_emotions": [],
  "has_slang": false,
  "slang_words": [],
  "context_emotion": "sadness",
  "context_confidence": 0.88
}
```

---

## Tech Stack

- **Deep Learning:** TensorFlow / Keras
- **Machine Learning:** scikit-learn
- **NLP:** NLTK, emoji
- **Web:** Flask
- **Data:** pandas, numpy
- **Visualisation:** matplotlib, seaborn

---

## Evaluation Metrics

- Accuracy, Precision, Recall, F1-Score (macro & micro)
- Hamming Loss, Jaccard Score (multi-label)
- Mean Absolute Error / MSE / RMSE (intensity regression)
- Confusion matrices (sarcasm, context models)
