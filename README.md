# 🎭 Emotion AI — Text Emotion Analyzer

A Flask web application that uses Machine Learning (Random Forest + TF-IDF) to detect emotions in text. Supports **English**, **Uzbek**, and mixed-language input.

---

## ✨ Features

- **Real-time emotion analysis** — Positive / Negative / Neutral
- **Confidence scores** with detailed probability bars
- **Analysis history** — last 100 analyses stored in session
- **Analytics dashboard** — distribution charts and insights
- **Multi-language support** — English + Uzbek
- **Standalone model trainer** — retrain with your own CSV data

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/emotion-ai.git
cd emotion-ai
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model *(first time only)*
```bash
python model_trainer.py
```
This creates `models/model.pkl` and `models/vectorizer.pkl`.

> **Note:** If you skip this step, the app will auto-train on first startup.

### 5. Run the app
```bash
python app.py
```
Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 📁 Project Structure

```
emotion-ai/
├── app.py                  # Flask application (main entry point)
├── model_trainer.py        # Standalone model training script
├── training_data.csv       # Training dataset (text, emotion)
├── requirements.txt
├── .gitignore
├── README.md
│
├── models/                 # Generated after training (git-ignored)
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── templates/              # Jinja2 HTML templates
│   ├── index.html          # Main analyzer page
│   ├── history.html        # Analysis history
│   └── analytics.html      # Statistics & charts
│
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── script.js
```

---

## 🔧 Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `SECRET_KEY` | `emotion_ai_secret_key_2024` | Flask session secret |
| `PORT` | `5000` | Server port |
| `FLASK_DEBUG` | `true` | Debug mode (`true`/`false`) |

Set them in a `.env` file or export before running:
```bash
export SECRET_KEY="your_strong_secret"
export FLASK_DEBUG=false
python app.py
```

---

## 🧠 Train with Custom Data

Prepare a CSV file with two columns:

```csv
text,emotion
I love this product!,positive
This is terrible.,negative
The weather is normal today.,neutral
```

Then run:
```bash
python model_trainer.py --csv path/to/your_data.csv
```

Available model options (`--model`):
- `random_forest` *(default, best accuracy)*
- `logistic_regression`
- `naive_bayes`

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Main analyzer page |
| `GET` | `/history` | Analysis history page |
| `GET` | `/analytics` | Analytics dashboard |
| `POST` | `/predict` | Predict emotion (JSON) |
| `POST` | `/clear_history` | Clear history |
| `GET` | `/api/stats` | Current stats (JSON) |

### POST `/predict`
```json
// Request
{ "text": "I am very happy today!" }

// Response
{
  "success": true,
  "emotion": "positive",
  "confidence": 94.5,
  "scores": {
    "positive": 94.5,
    "negative": 2.1,
    "neutral": 3.4
  }
}
```

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.10+ · Flask 3.0 |
| ML | scikit-learn · TF-IDF · Random Forest |
| Data | pandas · numpy |
| Frontend | HTML5 · CSS3 · Vanilla JS |
| Templates | Jinja2 |

---

## 📜 License

MIT License — feel free to use and modify.
