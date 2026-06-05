// Main JavaScript for Emotion Classification Web App

document.addEventListener('DOMContentLoaded', function() {
    const textInput = document.getElementById('text-input');
    const contextInput = document.getElementById('context-input');
    const predictBtn = document.getElementById('predict-btn');
    const resultsSection = document.getElementById('results-section');
    const errorMessage = document.getElementById('error-message');

    predictBtn.addEventListener('click', function() {
        analyzeText();
    });

    // Allow Enter key to submit (Ctrl+Enter or Cmd+Enter)
    textInput.addEventListener('keydown', function(e) {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            analyzeText();
        }
    });

    function analyzeText() {
        const text = textInput.value.trim();
        const context = contextInput.value.trim();

        if (!text) {
            showError('Please enter some text to analyze');
            return;
        }

        // Show loading state
        predictBtn.disabled = true;
        predictBtn.querySelector('.btn-text').style.display = 'none';
        predictBtn.querySelector('.btn-loader').style.display = 'inline';
        resultsSection.style.display = 'none';
        errorMessage.style.display = 'none';

        // Make API call
        fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                text: text,
                context: context
            })
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                displayResults(data);
            } else {
                showError(data.error || 'An error occurred');
            }
        })
        .catch(error => {
            showError('Error: ' + error.message);
        })
        .finally(() => {
            // Reset button
            predictBtn.disabled = false;
            predictBtn.querySelector('.btn-text').style.display = 'inline';
            predictBtn.querySelector('.btn-loader').style.display = 'none';
        });
    }

    function displayResults(data) {
        // Display emotions
        displayEmotions(data.emotions, data.emotion_scores);
        
        // Display intensities
        displayIntensities(data.intensities);
        
        // Display sarcasm
        displaySarcasm(data.is_sarcastic, data.sarcasm_score);
        
        // Display emoji
        if (data.has_emoji) {
            displayEmoji(data.emoji_emotions);
        } else {
            document.getElementById('emoji-card').style.display = 'none';
        }
        
        // Display slang
        if (data.has_slang) {
            displaySlang(data.slang_words);
        } else {
            document.getElementById('slang-card').style.display = 'none';
        }
        
        // Display context
        if (data.context_emotion) {
            displayContext(data.context_emotion, data.context_confidence);
        } else {
            document.getElementById('context-card').style.display = 'none';
        }

        // Show results
        resultsSection.style.display = 'block';
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    function displayEmotions(emotions, scores) {
        const emotionsDisplay = document.getElementById('emotions-display');
        const scoresDisplay = document.getElementById('emotion-scores');
        
        // Clear previous
        emotionsDisplay.innerHTML = '';
        scoresDisplay.innerHTML = '';
        
        if (emotions.length === 0) {
            emotionsDisplay.innerHTML = '<p style="color: #888;">No emotions detected</p>';
            return;
        }
        
        // Display emotion badges
        emotions.forEach(emotion => {
            const badge = document.createElement('span');
            badge.className = 'emotion-badge';
            badge.textContent = emotion.charAt(0).toUpperCase() + emotion.slice(1);
            emotionsDisplay.appendChild(badge);
        });
        
        // Display all emotion scores
        const emotionNames = {
            'anger': '😠 Anger',
            'fear': '😨 Fear',
            'joy': '😊 Joy',
            'love': '❤️ Love',
            'sadness': '😢 Sadness',
            'surprise': '😲 Surprise'
        };
        
        Object.entries(scores).forEach(([emotion, score]) => {
            const scoreItem = document.createElement('div');
            scoreItem.className = 'score-item';
            
            const emotionName = document.createElement('div');
            emotionName.className = 'emotion-name';
            emotionName.textContent = emotionNames[emotion] || emotion;
            
            const scoreBar = document.createElement('div');
            scoreBar.className = 'score-bar';
            
            const scoreFill = document.createElement('div');
            scoreFill.className = 'score-fill';
            scoreFill.style.width = (score * 100) + '%';
            
            const scoreValue = document.createElement('div');
            scoreValue.className = 'score-value';
            scoreValue.textContent = (score * 100).toFixed(1) + '%';
            
            scoreBar.appendChild(scoreFill);
            scoreItem.appendChild(emotionName);
            scoreItem.appendChild(scoreBar);
            scoreItem.appendChild(scoreValue);
            
            scoresDisplay.appendChild(scoreItem);
        });
    }

    function displayIntensities(intensities) {
        const intensitiesDisplay = document.getElementById('intensities-display');
        intensitiesDisplay.innerHTML = '';
        
        const emotionNames = {
            'anger': '😠 Anger',
            'fear': '😨 Fear',
            'joy': '😊 Joy',
            'love': '❤️ Love',
            'sadness': '😢 Sadness',
            'surprise': '😲 Surprise'
        };
        
        // Only show emotions with significant intensity (> 0.1)
        const significantIntensities = Object.entries(intensities)
            .filter(([emotion, intensity]) => intensity > 0.1)
            .sort((a, b) => b[1] - a[1]);
        
        if (significantIntensities.length === 0) {
            intensitiesDisplay.innerHTML = '<p style="color: #888;">No significant intensities detected</p>';
            return;
        }
        
        significantIntensities.forEach(([emotion, intensity]) => {
            const intensityItem = document.createElement('div');
            intensityItem.className = 'intensity-item';
            
            const label = document.createElement('div');
            label.className = 'intensity-label';
            label.innerHTML = `<span>${emotionNames[emotion] || emotion}</span><span>${(intensity * 100).toFixed(0)}%</span>`;
            
            const intensityBar = document.createElement('div');
            intensityBar.className = 'intensity-bar';
            
            const intensityFill = document.createElement('div');
            intensityFill.className = 'intensity-fill';
            intensityFill.style.width = (intensity * 100) + '%';
            intensityFill.textContent = (intensity * 100).toFixed(0) + '%';
            
            intensityBar.appendChild(intensityFill);
            intensityItem.appendChild(label);
            intensityItem.appendChild(intensityBar);
            
            intensitiesDisplay.appendChild(intensityItem);
        });
    }

    function displaySarcasm(isSarcastic, score) {
        const sarcasmDisplay = document.getElementById('sarcasm-display');
        const sarcasmTitle = document.getElementById('sarcasm-title');
        
        sarcasmTitle.textContent = isSarcastic ? '😏 Sarcasm Detection' : '😐 Sarcasm Detection';
        
        sarcasmDisplay.innerHTML = `
            <div class="sarcasm-icon">${isSarcastic ? '😏' : '😐'}</div>
            <div class="sarcasm-details">
                <div class="sarcasm-status ${isSarcastic ? 'sarcastic' : 'not-sarcastic'}">
                    ${isSarcastic ? 'Sarcastic' : 'Not Sarcastic'}
                </div>
                <div class="sarcasm-score">Confidence: ${(score * 100).toFixed(1)}%</div>
            </div>
        `;
    }

    function displayEmoji(emojiEmotions) {
        const emojiDisplay = document.getElementById('emoji-display');
        const emojiCard = document.getElementById('emoji-card');
        
        emojiCard.style.display = 'block';
        
        if (emojiEmotions.length === 0) {
            emojiDisplay.innerHTML = '<p style="color: #888;">Emojis detected but no emotion mapping found</p>';
            return;
        }
        
        emojiDisplay.innerHTML = `
            <p><strong>Emoji Emotions Detected:</strong></p>
            <div class="emoji-list">
                ${emojiEmotions.map(emotion => 
                    `<span class="emoji-badge">${emotion.charAt(0).toUpperCase() + emotion.slice(1)}</span>`
                ).join('')}
            </div>
        `;
    }

    function displaySlang(slangWords) {
        const slangDisplay = document.getElementById('slang-display');
        const slangCard = document.getElementById('slang-card');
        
        slangCard.style.display = 'block';
        
        if (slangWords.length === 0) {
            slangDisplay.innerHTML = '<p style="color: #888;">Slang detected but words not identified</p>';
            return;
        }
        
        slangDisplay.innerHTML = `
            <p><strong>Slang Words Found:</strong></p>
            <div class="slang-list">
                ${slangWords.map(word => 
                    `<span class="slang-badge">${word.toUpperCase()}</span>`
                ).join('')}
            </div>
        `;
    }

    function displayContext(contextEmotion, confidence) {
        const contextDisplay = document.getElementById('context-display');
        const contextCard = document.getElementById('context-card');
        
        contextCard.style.display = 'block';
        
        contextDisplay.innerHTML = `
            <p><strong>Context-Aware Emotion:</strong> <span style="font-size: 1.2em; font-weight: 600; color: #667eea;">${contextEmotion.charAt(0).toUpperCase() + contextEmotion.slice(1)}</span></p>
            <p style="margin-top: 10px; color: #888;">Confidence: ${(confidence * 100).toFixed(1)}%</p>
        `;
    }

    function showError(message) {
        errorMessage.textContent = message;
        errorMessage.style.display = 'block';
        errorMessage.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
});

