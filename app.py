from flask import Flask, render_template, request, jsonify, session
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os
from datetime import datetime
import re
import string

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'emotion_ai_secret_key_2024')

# Global variables
vectorizer = None
model = None
history = []

# Emotion keywords for better detection
EMOTION_PATTERNS = {
    'positive': [
        'happy', 'joy', 'excellent', 'great', 'good', 'amazing', 'wonderful',
        'fantastic', 'love', 'perfect', 'beautiful', 'awesome', 'best', 'glad',
        'excited', 'brilliant', 'superb', 'delighted', 'pleased', 'cheerful',
        'yaxshi', 'ajoyib', 'zo\'r', 'barakalla', 'qoyil', 'xursand',
        'smile', 'laugh', 'celebrate', 'success', 'win', 'achievement', 'proud',
        'thank', 'grateful', 'blessed', 'outstanding', 'impressive', 'lovely'
    ],
    'negative': [
        'sad', 'bad', 'terrible', 'awful', 'hate', 'worst', 'horrible',
        'disgusting', 'angry', 'disappointed', 'upset', 'depressed', 'unhappy',
        'miserable', 'painful', 'difficult', 'problem', 'issue', 'annoyed',
        'yomon', 'xafa', 'afsus', 'noqulay', 'dardsiz', 'norozi',
        'cry', 'fail', 'loss', 'mistake', 'regret', 'worry', 'fear',
        'frustrating', 'hopeless', 'disaster', 'nightmare', 'dreadful'
    ],
    'neutral': [
        'okay', 'fine', 'normal', 'average', 'standard', 'regular', 'usual',
        'typical', 'moderate', 'acceptable', 'fair', 'common', 'ordinary',
        'oddiy', 'mayli', 'shunday', 'ancha',
        'maybe', 'perhaps', 'possibly', 'might', 'could', 'information', 'fact',
        'report', 'data', 'update', 'meeting', 'schedule', 'notice'
    ]
}


def preprocess_text(text):
    """Advanced text preprocessing"""
    if not text or not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'\b\d+\b', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation.replace('.', '').replace('!', '').replace('?', '')))
    text = ' '.join(text.split())
    return text


def calculate_emotion_score(text):
    """Calculate emotion scores based on keywords"""
    text_lower = text.lower()
    scores = {'positive': 0, 'negative': 0, 'neutral': 0}
    for emotion, keywords in EMOTION_PATTERNS.items():
        for keyword in keywords:
            if keyword in text_lower:
                scores[emotion] += 1
    return scores


def create_training_data():
    """Create comprehensive training dataset"""
    # Try to load from CSV first
    csv_path = os.path.join(os.path.dirname(__file__), 'training_data.csv')
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 100:
        try:
            df = pd.read_csv(csv_path)
            if 'text' in df.columns and 'emotion' in df.columns and len(df) > 10:
                print(f"Loaded {len(df)} samples from training_data.csv")
                return df
        except Exception as e:
            print(f"Could not load CSV: {e}")

    # Built-in training data
    data = {
        'text': [
            # --- POSITIVE (English) ---
            "I am so happy today! Everything is going great!",
            "This is the best day of my life! I love it!",
            "Excellent work! You did an amazing job!",
            "I feel wonderful and excited about the future!",
            "What a beautiful and perfect moment!",
            "I'm so glad and thankful for this opportunity!",
            "This is absolutely fantastic! I love every moment!",
            "Great news! Everything turned out perfectly!",
            "I'm thrilled and delighted with the results!",
            "Brilliant performance! You are the best!",
            "Amazing experience! I couldn't be happier!",
            "Wonderful day with friends and family!",
            "I feel blessed and grateful for everything!",
            "Outstanding achievement! Well done!",
            "This brings me so much joy and happiness!",
            "Perfect weather for a perfect day!",
            "I'm excited about this new adventure!",
            "Such a lovely and beautiful surprise!",
            "Fantastic news! Dreams do come true!",
            "I'm proud of what we accomplished together!",
            "This is incredible! I love this so much!",
            "Thank you! This is the best gift ever!",
            "Absolutely loved it! Highly recommend!",
            "I feel on top of the world today!",
            "Such a heartwarming and beautiful story!",
            # --- POSITIVE (Uzbek) ---
            "Bugun juda yaxshi kun! Hammasi ajoyib!",
            "Men juda xursandman! Zo'r!",
            "Bu eng yaxshi natija! Barakalla!",
            "Ajoyib ish! Judayam yaxshi!",
            "Qoyil! Men juda xursandman!",
            "Bugun hammasi joyida, juda yaxshi!",
            "Zo'r yangilik! Men baxtiyorman!",
            # --- NEGATIVE (English) ---
            "I am so sad and disappointed today.",
            "This is terrible! I hate everything about it!",
            "Worst experience ever! Never again!",
            "I feel awful and depressed about this situation.",
            "This is horrible! What a disaster!",
            "I'm angry and frustrated with these problems!",
            "Disgusting behavior! This is unacceptable!",
            "I'm so upset and hurt by what happened.",
            "Terrible news! Everything went wrong!",
            "This is a nightmare! I can't believe it!",
            "Awful experience! Complete waste of time!",
            "I'm miserable and unhappy with the outcome.",
            "This is painful and difficult to accept.",
            "Annoyed and irritated by constant issues!",
            "What a bad and unfortunate situation!",
            "I regret this decision completely!",
            "Disappointing results! Not what I expected!",
            "This makes me so sad and worried!",
            "Horrible day! Everything failed!",
            "I'm stressed and overwhelmed with problems!",
            "I feel hopeless and completely lost.",
            "This is a dreadful experience, I'm very upset.",
            "Terrible service! I'm very angry right now.",
            "I'm devastated by the news. This is awful.",
            "What a failure! Nothing worked as planned.",
            # --- NEGATIVE (Uzbek) ---
            "Bugun juda yomon kun. Xafa bo'ldim.",
            "Bu juda yomon! Men norozi!",
            "Eng yomon natija! Afsus!",
            "Noqulay vaziyat! Xafa bo'ldim!",
            "Juda yomon! Men g'azablandim!",
            "Bu haqiqatan ham yomon, umid yo'q.",
            "Qattiq xafa bo'ldim, bu to'g'ri emas.",
            # --- NEUTRAL (English) ---
            "The weather is okay today.",
            "This is just a normal day like any other.",
            "The report contains standard information.",
            "It's an average performance, nothing special.",
            "This is acceptable but not extraordinary.",
            "The meeting was regular and typical.",
            "Just some usual updates and information.",
            "It's fine, I guess. Nothing to complain about.",
            "This is moderate quality, neither good nor bad.",
            "The situation is normal and stable.",
            "It's a typical weekday with usual activities.",
            "The product is standard, meets basic requirements.",
            "This is common practice in the industry.",
            "The results are fair and reasonable.",
            "It's an ordinary event, nothing remarkable.",
            "Maybe this will work, maybe not.",
            "Could be better, could be worse.",
            "The information is factual and straightforward.",
            "This is neither positive nor negative.",
            "Just sharing some general observations.",
            "The schedule has been updated as usual.",
            "Okay, noted. I will check later.",
            "The data shows average consumption this month.",
            "This document provides standard guidelines.",
            "The process is ongoing and normal.",
            # --- NEUTRAL (Uzbek) ---
            "Bugun oddiy kun. Hech narsa yangilik yo'q.",
            "Normal holat. Hammasi mayli.",
            "Shunchaki ma'lumot. Oddiy.",
            "Ancha yaxshi. Yomon ham emas.",
            "Mayli, shunday bo'lsin.",
            "Oddiy ish kuni, hech narsa o'zgarmadi.",
            "Ma'lumot uchun rahmat, ko'rib chiqaman.",
        ],
        'emotion': (
            ['positive'] * 32 +
            ['negative'] * 32 +
            ['neutral'] * 32
        )
    }

    df = pd.DataFrame(data)
    return df


def train_model():
    """Train the emotion classification model"""
    global vectorizer, model

    print("Creating training data...")
    df = create_training_data()

    df['processed_text'] = df['text'].apply(preprocess_text)

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 3),
        min_df=1,
        max_df=0.95,
        strip_accents='unicode',
        analyzer='word',
        token_pattern=r'\w{1,}',
        sublinear_tf=True
    )

    X = vectorizer.fit_transform(df['processed_text'])
    y = df['emotion']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(models_dir, exist_ok=True)
    with open(os.path.join(models_dir, 'vectorizer.pkl'), 'wb') as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(models_dir, 'model.pkl'), 'wb') as f:
        pickle.dump(model, f)

    print("\nModel saved successfully to models/ folder!")
    return accuracy


def load_model():
    """Load trained model, train if not found"""
    global vectorizer, model

    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    vec_path = os.path.join(models_dir, 'vectorizer.pkl')
    mod_path = os.path.join(models_dir, 'model.pkl')

    try:
        if os.path.exists(vec_path) and os.path.exists(mod_path):
            with open(vec_path, 'rb') as f:
                vectorizer = pickle.load(f)
            with open(mod_path, 'rb') as f:
                model = pickle.load(f)
            print("Model loaded successfully from models/ folder!")
            return True
        else:
            print("Model files not found. Training new model...")
            train_model()
            return True
    except Exception as e:
        print(f"Error loading model: {e}. Retraining...")
        train_model()
        return True


def predict_emotion(text):
    """Predict emotion with confidence scores"""
    if not text or len(text.strip()) < 2:
        return {
            'emotion': 'neutral',
            'confidence': 0,
            'scores': {'positive': 0.0, 'negative': 0.0, 'neutral': 100.0}
        }

    processed_text = preprocess_text(text)
    keyword_scores = calculate_emotion_score(text)
    text_vectorized = vectorizer.transform([processed_text])

    emotion = model.predict(text_vectorized)[0]
    probabilities = model.predict_proba(text_vectorized)[0]

    classes = model.classes_
    prob_dict = {classes[i]: float(probabilities[i]) for i in range(len(classes))}

    # Ensure all three keys exist
    for key in ['positive', 'negative', 'neutral']:
        if key not in prob_dict:
            prob_dict[key] = 0.0

    # Boost keyword-detected emotion if strong signal
    max_keyword_emotion = max(keyword_scores, key=keyword_scores.get)
    if keyword_scores[max_keyword_emotion] >= 2:
        boost = min(0.25, keyword_scores[max_keyword_emotion] * 0.05)
        prob_dict[max_keyword_emotion] = min(1.0, prob_dict[max_keyword_emotion] + boost)

    # Normalize to percentages
    total = sum(prob_dict.values())
    if total > 0:
        prob_dict = {k: (v / total) * 100 for k, v in prob_dict.items()}

    final_emotion = max(prob_dict, key=prob_dict.get)
    confidence = prob_dict[final_emotion]

    return {
        'emotion': final_emotion,
        'confidence': round(confidence, 2),
        'scores': {k: round(v, 2) for k, v in prob_dict.items()}
    }


# ── Routes ────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/history')
def history_page():
    return render_template('history.html', history=history)


@app.route('/analytics')
def analytics_page():
    if not history:
        stats = {'total': 0, 'positive': 0, 'negative': 0, 'neutral': 0}
    else:
        stats = {
            'total': len(history),
            'positive': len([h for h in history if h['emotion'] == 'positive']),
            'negative': len([h for h in history if h['emotion'] == 'negative']),
            'neutral':  len([h for h in history if h['emotion'] == 'neutral'])
        }
    return render_template('analytics.html', stats=stats, history=history)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No JSON data received'}), 400

        text = data.get('text', '').strip()

        if not text or len(text) < 2:
            return jsonify({'success': False, 'error': 'Please enter at least 2 characters'}), 400

        result = predict_emotion(text)

        history_entry = {
            'text': text[:300],  # limit stored text length
            'emotion': result['emotion'],
            'confidence': result['confidence'],
            'scores': result['scores'],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        history.append(history_entry)

        if len(history) > 100:
            history.pop(0)

        return jsonify({
            'success': True,
            'emotion': result['emotion'],
            'confidence': result['confidence'],
            'scores': result['scores']
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/clear_history', methods=['POST'])
def clear_history():
    global history
    history = []
    return jsonify({'success': True})


@app.route('/api/stats')
def api_stats():
    """API endpoint for real-time stats"""
    if not history:
        return jsonify({'total': 0, 'positive': 0, 'negative': 0, 'neutral': 0})
    return jsonify({
        'total': len(history),
        'positive': len([h for h in history if h['emotion'] == 'positive']),
        'negative': len([h for h in history if h['emotion'] == 'negative']),
        'neutral':  len([h for h in history if h['emotion'] == 'neutral'])
    })


# ── Startup ───────────────────────────────────────────────────────
load_model()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'true').lower() == 'true'
    app.run(debug=debug, host='0.0.0.0', port=port)
