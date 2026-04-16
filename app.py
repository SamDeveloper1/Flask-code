from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pickle
import torch
import torch.nn as nn
import numpy as np
import re
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

app = Flask(__name__)
CORS(app)

stop_words = set(stopwords.words('english'))

# ── LSTM Model Definition ──────────────────────────────────────
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super(LSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm      = nn.LSTM(embed_dim, hidden_dim,
                                 batch_first=True, dropout=0.2)
        self.dropout   = nn.Dropout(0.3)
        self.fc        = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        out = self.dropout(hidden[-1])
        return self.fc(out)

# ── Text Cleaning ──────────────────────────────────────────────
def clean_text(text):
    if not text: return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\brt\b', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = ' '.join([w for w in text.split() if w not in stop_words])
    return text

# ── Encode for LSTM ────────────────────────────────────────────
def encode_text(text, vocab, max_len=150):
    tokens = [vocab.get(w, 1) for w in text.split()][:max_len]
    tokens += [0] * (max_len - len(tokens))
    return torch.tensor([tokens], dtype=torch.long)

# ── Load All Models ────────────────────────────────────────────
print("Loading models...")

# Logistic Regression
lr_fake    = joblib.load('../models/lr_fake.pkl')
lr_hate    = joblib.load('../models/lr_hate.pkl')
tfidf_fake = joblib.load('../models/tfidf_fake.pkl')
tfidf_hate = joblib.load('../models/tfidf_hate.pkl')

# Vocabularies
with open('../models/vocab_fake.pkl', 'rb') as f:
    vocab_fake = pickle.load(f)
with open('../models/vocab_hate.pkl', 'rb') as f:
    vocab_hate = pickle.load(f)

# LSTM Models
lstm_fake = LSTMClassifier(10000, 64, 64, 2)
lstm_fake.load_state_dict(torch.load('../models/lstm_fake.pt',
                          map_location=torch.device('cpu')))
lstm_fake.eval()

lstm_hate = LSTMClassifier(10000, 64, 64, 3)
lstm_hate.load_state_dict(torch.load('../models/lstm_hate.pt',
                          map_location=torch.device('cpu')))
lstm_hate.eval()

print("✅ All models loaded!")

# ── Routes ─────────────────────────────────────────────────────

@app.route('/', methods=['GET'])
def home():
    return jsonify({"message": "Fake News & Hate Speech Detection API", 
                    "status": "running"})

# ── Fake News Prediction ───────────────────────────────────────
@app.route('/predict/fakenews', methods=['POST'])
def predict_fakenews():
    try:
        data  = request.get_json()
        text  = data.get('text', '')
        model = data.get('model', 'lr')   # 'lr' or 'lstm'

        if not text.strip():
            return jsonify({"error": "No text provided"}), 400

        cleaned = clean_text(text)
        labels  = ['Real News', 'Fake News']

        if model == 'lr':
            vec   = tfidf_fake.transform([cleaned])
            pred  = int(lr_fake.predict(vec)[0])
            probs = lr_fake.predict_proba(vec)[0].tolist()
        else:
            enc   = encode_text(cleaned, vocab_fake)
            with torch.no_grad():
                out   = lstm_fake(enc)
                probs = torch.softmax(out, dim=1).numpy()[0].tolist()
                pred  = int(np.argmax(probs))

        return jsonify({
            "prediction" : labels[pred],
            "confidence" : round(probs[pred] * 100, 2),
            "probabilities": {
                "Real News" : round(probs[0] * 100, 2),
                "Fake News" : round(probs[1] * 100, 2)
            },
            "model_used" : "Logistic Regression" if model == 'lr' else "LSTM",
            "cleaned_text": cleaned
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Hate Speech Prediction ─────────────────────────────────────
@app.route('/predict/hatespeech', methods=['POST'])
def predict_hatespeech():
    try:
        data  = request.get_json()
        text  = data.get('text', '')
        model = data.get('model', 'lr')

        if not text.strip():
            return jsonify({"error": "No text provided"}), 400

        cleaned = clean_text(text)
        labels  = ['Hate Speech', 'Offensive', 'Neither']

        if model == 'lr':
            vec   = tfidf_hate.transform([cleaned])
            pred  = int(lr_hate.predict(vec)[0])
            probs = lr_hate.predict_proba(vec)[0].tolist()
        else:
            enc   = encode_text(cleaned, vocab_hate)
            with torch.no_grad():
                out   = lstm_hate(enc)
                probs = torch.softmax(out, dim=1).numpy()[0].tolist()
                pred  = int(np.argmax(probs))

        return jsonify({
            "prediction"  : labels[pred],
            "confidence"  : round(probs[pred] * 100, 2),
            "probabilities": {
                "Hate Speech": round(probs[0] * 100, 2),
                "Offensive"  : round(probs[1] * 100, 2),
                "Neither"    : round(probs[2] * 100, 2)
            },
            "model_used"  : "Logistic Regression" if model == 'lr' else "LSTM",
            "cleaned_text": cleaned
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Model Results ──────────────────────────────────────────────
@app.route('/results', methods=['GET'])
def get_results():
    results = [
        {"model": "Logistic Regression", "dataset": "Fake News",
         "accuracy": 0.9548, "f1_score": 0.9548},
        {"model": "Logistic Regression", "dataset": "Hate Speech",
         "accuracy": 0.8910, "f1_score": 0.8776},
        {"model": "LSTM",                "dataset": "Fake News",
         "accuracy": 0.9376, "f1_score": 0.9376},
        {"model": "LSTM",                "dataset": "Hate Speech",
         "accuracy": 0.7747, "f1_score": 0.6763},
        {"model": "BERT",                "dataset": "Fake News",
         "accuracy": None,   "f1_score": None},
        {"model": "BERT",                "dataset": "Hate Speech",
         "accuracy": None,   "f1_score": None},
    ]
    return jsonify(results)


# ── Run ────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)