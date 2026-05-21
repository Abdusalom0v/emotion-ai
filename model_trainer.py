"""
Emotion AI — Standalone Model Trainer
Run this script once to train and save the model before starting the app.

Usage:
    python model_trainer.py
    python model_trainer.py --csv path/to/your_data.csv
"""

import argparse
import os
import pickle
import re
import string

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# ── Text Preprocessing ────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """Clean and normalize input text."""
    if not text or not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'\b\d+\b', '', text)
    keep = set('.!?')
    punct = ''.join(c for c in string.punctuation if c not in keep)
    text = text.translate(str.maketrans('', '', punct))
    text = ' '.join(text.split())
    return text


# ── Training Data ─────────────────────────────────────────────────

TRAINING_SAMPLES = {
    'positive': [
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
        "Such a heartwarming and beautiful experience!",
        "I'm overjoyed with the outcome!",
        "What a magnificent achievement!",
        "I adore this! Simply perfect.",
        "This exceeded all my expectations!",
        "I'm genuinely happy and grateful.",
        # Uzbek
        "Bugun juda yaxshi kun! Hammasi ajoyib!",
        "Men juda xursandman! Zo'r!",
        "Bu eng yaxshi natija! Barakalla!",
        "Ajoyib ish! Judayam yaxshi!",
        "Qoyil! Men juda xursandman!",
        "Bugun hammasi joyida, juda yaxshi!",
        "Zo'r yangilik! Men baxtiyorman!",
        "Judayam ajoyib! Rahmat!",
    ],
    'negative': [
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
        "I can't stand this anymore. It's too much.",
        "This is deeply disappointing and hurtful.",
        "I'm furious about what just happened.",
        "Everything is falling apart. I'm miserable.",
        "This was a complete disaster from start to finish.",
        # Uzbek
        "Bugun juda yomon kun. Xafa bo'ldim.",
        "Bu juda yomon! Men norozi!",
        "Eng yomon natija! Afsus!",
        "Noqulay vaziyat! Xafa bo'ldim!",
        "Juda yomon! Men g'azablandim!",
        "Bu haqiqatan ham yomon, umid yo'q.",
        "Qattiq xafa bo'ldim, bu to'g'ri emas.",
        "Men juda qiynaldim. Yomon natija.",
    ],
    'neutral': [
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
        "I received the package as expected.",
        "The meeting covered routine matters.",
        "This is a regular status update.",
        "The form has been submitted successfully.",
        "Information has been processed accordingly.",
        # Uzbek
        "Bugun oddiy kun. Hech narsa yangilik yo'q.",
        "Normal holat. Hammasi mayli.",
        "Shunchaki ma'lumot. Oddiy.",
        "Ancha yaxshi. Yomon ham emas.",
        "Mayli, shunday bo'lsin.",
        "Oddiy ish kuni, hech narsa o'zgarmadi.",
        "Ma'lumot uchun rahmat, ko'rib chiqaman.",
        "Hujjat qabul qilindi. Tekshirib ko'raman.",
    ],
}


def build_dataframe(csv_path: str = None) -> pd.DataFrame:
    """Build training DataFrame from CSV or built-in samples."""
    if csv_path and os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            if {'text', 'emotion'}.issubset(df.columns) and len(df) >= 30:
                print(f"✅ Loaded {len(df)} samples from {csv_path}")
                return df[['text', 'emotion']].dropna()
        except Exception as e:
            print(f"⚠️  Could not read CSV: {e}. Using built-in data.")

    rows = []
    for label, texts in TRAINING_SAMPLES.items():
        for t in texts:
            rows.append({'text': t, 'emotion': label})

    df = pd.DataFrame(rows)
    print(f"✅ Built {len(df)} training samples from built-in dataset.")
    return df


# ── Model Training ────────────────────────────────────────────────

MODELS = {
    'random_forest': RandomForestClassifier(
        n_estimators=200, max_depth=20,
        min_samples_split=2, min_samples_leaf=1,
        random_state=42, n_jobs=-1
    ),
    'logistic_regression': LogisticRegression(
        C=1.0, max_iter=1000, random_state=42, multi_class='auto'
    ),
    'naive_bayes': MultinomialNB(alpha=0.1),
}


def train(csv_path: str = None, model_name: str = 'random_forest',
          output_dir: str = 'models') -> dict:
    """
    Train and evaluate emotion classification model.

    Args:
        csv_path:    Optional path to CSV with 'text' and 'emotion' columns.
        model_name:  One of 'random_forest', 'logistic_regression', 'naive_bayes'.
        output_dir:  Directory where model files will be saved.

    Returns:
        dict with accuracy and classification report.
    """
    print("\n" + "="*55)
    print("   Emotion AI — Model Trainer")
    print("="*55)

    # ── Data ──────────────────────────────────────────────────────
    df = build_dataframe(csv_path)
    df['processed'] = df['text'].apply(preprocess_text)
    df = df[df['processed'].str.strip() != ''].reset_index(drop=True)

    print(f"\nClass distribution:")
    print(df['emotion'].value_counts().to_string())

    X = df['processed']
    y = df['emotion']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # ── Vectorizer ────────────────────────────────────────────────
    vec = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 3),
        min_df=1,
        max_df=0.95,
        strip_accents='unicode',
        analyzer='word',
        token_pattern=r'\w{1,}',
        sublinear_tf=True
    )

    X_train_vec = vec.fit_transform(X_train)
    X_test_vec  = vec.transform(X_test)

    # ── Model ─────────────────────────────────────────────────────
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(MODELS.keys())}")

    clf = MODELS[model_name]
    print(f"\n🚀 Training {model_name}...")
    clf.fit(X_train_vec, y_train)

    # ── Evaluation ────────────────────────────────────────────────
    y_pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"\n{'─'*40}")
    print(f"  Accuracy : {acc * 100:.2f}%")
    print(f"{'─'*40}")
    print(report)

    # ── Cross-validation ──────────────────────────────────────────
    all_vec = vec.transform(X)
    cv_scores = cross_val_score(clf, all_vec, y, cv=5, scoring='accuracy')
    print(f"  5-Fold CV Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    # ── Save ──────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    vec_path = os.path.join(output_dir, 'vectorizer.pkl')
    mod_path = os.path.join(output_dir, 'model.pkl')

    with open(vec_path, 'wb') as f:
        pickle.dump(vec, f)
    with open(mod_path, 'wb') as f:
        pickle.dump(clf, f)

    print(f"\n✅ Saved vectorizer → {vec_path}")
    print(f"✅ Saved model      → {mod_path}")
    print("="*55 + "\n")

    return {
        'accuracy': acc,
        'report': report,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
    }


# ── CLI ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Emotion AI model')
    parser.add_argument('--csv',   default=None,            help='Path to training CSV')
    parser.add_argument('--model', default='logistic_regression', help='Model name')
    parser.add_argument('--out',   default='models',        help='Output directory')
    args = parser.parse_args()

    results = train(csv_path=args.csv, model_name=args.model, output_dir=args.out)
    print(f"Final accuracy: {results['accuracy']*100:.2f}%")
