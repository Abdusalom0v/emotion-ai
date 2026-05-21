// DOM Elements
const textInput = document.getElementById('textInput');
const charCount = document.getElementById('charCount');
const analyzeBtn = document.getElementById('analyzeBtn');
const loadingSection = document.getElementById('loadingSection');
const resultSection = document.getElementById('resultSection');
const errorSection = document.getElementById('errorSection');
const analyzeAgainBtn = document.getElementById('analyzeAgainBtn');
const errorRetryBtn = document.getElementById('errorRetryBtn');

// Character counter
textInput?.addEventListener('input', () => {
    const count = textInput.value.length;
    charCount.textContent = count;
    
    // Change color based on length
    if (count === 0) {
        charCount.style.color = '#999';
    } else if (count < 10) {
        charCount.style.color = '#f59e0b';
    } else {
        charCount.style.color = '#10b981';
    }
});

// Analyze button click handler
analyzeBtn?.addEventListener('click', async () => {
    const text = textInput.value.trim();
    
    if (!text || text.length < 2) {
        showError('Please enter at least 2 characters to analyze');
        return;
    }
    
    // Show loading
    hideAllSections();
    loadingSection.classList.remove('hidden');
    analyzeBtn.disabled = true;
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text: text })
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResult(data, text);
        } else {
            showError(data.error || 'Analysis failed. Please try again.');
        }
    } catch (error) {
        showError('Network error. Please check your connection and try again.');
    } finally {
        analyzeBtn.disabled = false;
    }
});

// Display result
function displayResult(data, text) {
    hideAllSections();
    
    const emotion = data.emotion;
    const confidence = data.confidence;
    const scores = data.scores;
    
    // Set emotion badge
    const emotionBadge = document.getElementById('emotionBadge');
    emotionBadge.textContent = emotion.charAt(0).toUpperCase() + emotion.slice(1);
    emotionBadge.className = `emotion-badge ${emotion}`;
    
    // Set emotion icon
    const emotionIcon = document.getElementById('emotionIcon');
    if (emotion === 'positive') {
        emotionIcon.textContent = '😊';
    } else if (emotion === 'negative') {
        emotionIcon.textContent = '😔';
    } else {
        emotionIcon.textContent = '😐';
    }
    
    // Set detected emotion text
    document.getElementById('detectedEmotion').textContent = 
        emotion.charAt(0).toUpperCase() + emotion.slice(1) + ' Emotion';
    
    // Set confidence
    document.getElementById('confidenceValue').textContent = confidence;
    
    // Set score bars
    document.getElementById('positiveScore').textContent = scores.positive.toFixed(1) + '%';
    document.getElementById('negativeScore').textContent = scores.negative.toFixed(1) + '%';
    document.getElementById('neutralScore').textContent = scores.neutral.toFixed(1) + '%';
    
    document.getElementById('positiveFill').style.width = scores.positive + '%';
    document.getElementById('negativeFill').style.width = scores.negative + '%';
    document.getElementById('neutralFill').style.width = scores.neutral + '%';
    
    // Set analyzed text
    document.getElementById('analyzedText').textContent = text;
    
    // Show result section with animation
    resultSection.classList.remove('hidden');
}

// Show error
function showError(message) {
    hideAllSections();
    document.getElementById('errorMessage').textContent = message;
    errorSection.classList.remove('hidden');
}

// Hide all sections
function hideAllSections() {
    loadingSection.classList.add('hidden');
    resultSection.classList.add('hidden');
    errorSection.classList.add('hidden');
}

// Analyze again button
analyzeAgainBtn?.addEventListener('click', () => {
    hideAllSections();
    textInput.value = '';
    charCount.textContent = '0';
    charCount.style.color = '#999';
    textInput.focus();
});

// Error retry button
errorRetryBtn?.addEventListener('click', () => {
    hideAllSections();
    textInput.focus();
});

// Enter key to analyze
textInput?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && e.ctrlKey) {
        analyzeBtn.click();
    }
});

// Add tooltip for Ctrl+Enter
textInput?.setAttribute('title', 'Press Ctrl+Enter to analyze quickly');