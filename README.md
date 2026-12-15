# SpamGuard NN — Spam Email Detection Using Neural Network

A full-stack email spam detection application powered by a **TensorFlow/Keras Multi-Layer Perceptron (MLP)** trained on **TF-IDF** text features, served via a **Flask** REST API, and paired with a **React + Vite + Tailwind CSS** dashboard.

---

## Features

- **Real-time email classification**: Analyze an email subject and body through `/api/predict` to get a `SPAM` or `HAM` verdict, raw spam probability, prediction confidence, and top weighted TF-IDF terms.
- **Evaluation dashboard**: Inspect live test-set metrics (`backend/results/metrics.json`) including accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, training/validation curves, and baseline comparisons against Logistic Regression and Multinomial Naive Bayes.
- **Model architecture view**: Interactive pipeline diagram, activation/loss formulas (`ReLU`, `Sigmoid`, `Binary Crossentropy`), and live model metadata from `/api/model-info`.
- **Session prediction history**: Browser-local (`localStorage`) history and spam/ham statistics on the Dashboard with one-click clearing and no external database setup.

---

## Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Real-Time Email Analysis (SPAM & HAM)
![Spam Prediction](screenshots/analyze-spam.png)
![Legitimate Email Prediction](screenshots/analyze-ham.png)

### Model Evaluation
![Model Evaluation](screenshots/evaluation.png)

### Model Architecture
![Model Architecture](screenshots/architecture.png)

---

## Project Structure

```text
spam-email-neural-network/
├── backend/
│   ├── data/
│   │   └── enron_spam_data.csv      # Enron Spam Dataset (see Dataset Setup)
│   ├── model/
│   │   ├── spam_model.keras         # Trained Keras MLP model
│   │   ├── tfidf_vectorizer.joblib  # Fitted TF-IDF vectorizer
│   │   └── metadata.json            # Architecture and dataset metadata
│   ├── results/
│   │   ├── metrics.json             # Evaluation metrics and training history
│   │   ├── accuracy_curve.png       # Generated evaluation charts
│   │   ├── loss_curve.png
│   │   ├── confusion_matrix.png
│   │   └── roc_curve.png
│   ├── utils/
│   │   ├── __init__.py
│   │   └── explain.py               # Top TF-IDF term extraction
│   ├── app.py                       # Flask API server
│   ├── preprocess.py                # Shared text preprocessing (train & inference)
│   ├── train.py                     # End-to-end training and evaluation pipeline
│   ├── evaluate.py                  # Standalone evaluation of saved artifacts
│   └── requirements.txt             # Python dependencies
├── frontend/
│   ├── public/
│   │   └── favicon.svg
│   ├── src/
│   │   ├── components/              # Card, ConceptCard, LayerDiagram, ResultCard, Sidebar, StatCard, TopBar
│   │   ├── pages/                   # Dashboard, Analyze, Architecture, Evaluation, About
│   │   ├── services/                # api.js, predictionHistory.js
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── screenshots/                     # Application UI screenshots
├── .gitignore
└── README.md
```

---

## Model & Pipeline Overview

1. **Preprocessing (`backend/preprocess.py`)**: Fills missing values, duplicates the subject (`subject + subject + body`) so short subject cues are preserved alongside longer bodies, lowercases text, strips URLs, email addresses, digits, and punctuation, and normalizes whitespace.
2. **Feature Extraction**: `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)` fit strictly on the 80% stratified training split (`random_state=42`) to avoid data leakage.
3. **Neural Network (`backend/train.py`)**:
   - `Input(5000)`
   - `Dense(128, activation="relu")`
   - `Dense(64, activation="relu")`
   - `Dropout(0.3)`
   - `Dense(1, activation="sigmoid")`
4. **Training Configuration**: `Adam(learning_rate=0.001)`, `binary_crossentropy` loss, balanced class weights, batch size `64`, `validation_split=0.1`, and `EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)`.
5. **Explainability Note**: `top_terms` returned by `/api/predict` lists the email tokens with the highest non-zero TF-IDF weights fed into the input layer. Because hidden layers apply non-linear transformations, these terms indicate input salience rather than exact causal feature attributions.

---

## Dataset Setup

This project uses the **Enron Spam Dataset** (`33,716` raw emails; `33,662` after dropping rows with empty cleaned text, split `26,929` train / `6,733` test, ~50.85% spam).

- **Required columns**: `Subject`, `Message`, `Spam/Ham` (`spam` / `ham`)
- **Source**: [MWiechmann/enron_spam_data](https://github.com/MWiechmann/enron_spam_data)
- **Location**: `backend/data/enron_spam_data.csv`

> Note: `backend/data/*.csv`, `backend/model/*`, and `backend/results/*` (except `.gitkeep`) are gitignored. If you clone this repository fresh, download `enron_spam_data.csv` into `backend/data/` and run `train.py` before starting the API.

**Known Limitations**: The dataset comes from an early-2000s English corporate email corpus, so performance on non-English emails, SMS messages, or modern phishing techniques may differ from test metrics.

---

## Evaluation Results

Measured on the `6,733`-email held-out test set (`3,309` HAM, `3,424` SPAM) using the saved model (`backend/results/metrics.json`):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **MLP Neural Network** | **98.96%** | **98.61%** | **99.36%** | **98.98%** | **0.9992** |
| Logistic Regression | 98.96% | 98.38% | 99.59% | 98.98% | 0.9991 |
| Multinomial Naive Bayes | 98.34% | 97.94% | 98.80% | 98.37% | 0.9979 |

Confusion matrix for the MLP Neural Network (`[[TN, FP], [FN, TP]]`): `[[3261, 48], [22, 3402]]`.

---

## Getting Started

### Prerequisites

- **Python** 3.10+ (tested with Python 3.12)
- **Node.js** 18+ and **npm**

### 1. Backend Setup

```bash
cd backend
python -m venv venv
```

Activate the virtual environment:

- **Windows (PowerShell)**: `.\venv\Scripts\Activate.ps1`
- **Windows (CMD)**: `venv\Scripts\activate.bat`
- **macOS / Linux**: `source venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

> `requirements.txt` uses `tensorflow-cpu`. If you have GPU support and want CUDA acceleration, replace `tensorflow-cpu` with `tensorflow` (or `tensorflow-macos` on Apple Silicon).

### 2. Train & Evaluate the Model

Make sure `backend/data/enron_spam_data.csv` is present, then run:

```bash
python train.py
```

This creates `backend/model/` artifacts (`spam_model.keras`, `tfidf_vectorizer.joblib`, `metadata.json`) and `backend/results/` outputs (`metrics.json` and PNG plots).

To re-evaluate the saved model without retraining:

```bash
python evaluate.py
```

### 3. Start the Flask API

From either `backend/` or the repository root:

```bash
python backend/app.py
```

The API listens on `http://localhost:5000` by default (override with the `PORT` environment variable, and enable Flask debug mode only when needed via `FLASK_DEBUG=true`).

### 4. Start the Frontend

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies all `/api/*` requests to `http://localhost:5000` (configured in `frontend/vite.config.js`).

Other frontend scripts:

```bash
npm run lint     # Run oxlint
npm run build    # Build production bundle to frontend/dist/
npm run preview  # Preview the production build locally
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Plain-text service status |
| `GET` | `/api/health` | JSON health check and `model_loaded` boolean |
| `POST` | `/api/predict` | Classify `{ "subject": "...", "body": "..." }` as `SPAM` or `HAM` |
| `GET` | `/api/metrics` | Return saved evaluation metrics from `backend/results/metrics.json` |
| `GET` | `/api/model-info` | Return model metadata from `backend/model/metadata.json` |

**Example request:**

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"subject":"Congratulations! You won a prize","body":"Click here to claim your reward now."}'
```

**Example response:**

```json
{
  "success": true,
  "label": "SPAM",
  "probability": 0.9732,
  "confidence": 0.9732,
  "model": "MLP Neural Network (TF-IDF + Dense layers)",
  "top_terms": [
    { "term": "prize", "weight": 0.5423 },
    { "term": "congratulations", "weight": 0.4989 }
  ],
  "explanation_note": "These are the words from your email with the highest TF-IDF weight..."
}
```

---

## Tech Stack

- **Frontend**: React 19, Vite 8, Tailwind CSS v4, React Router, Recharts, Lucide React
- **Backend**: Python, Flask, Flask-CORS
- **ML / Data**: TensorFlow / Keras, Scikit-learn, Pandas, NumPy, Joblib, Matplotlib

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `/api/health` returns `model_loaded: false` | Run `python backend/train.py` and restart `python backend/app.py` |
| Frontend displays `Backend unreachable` | Ensure the Flask server is running on port `5000` |
| `train.py` fails with `Dataset not found` | Place `enron_spam_data.csv` in `backend/data/` |
| Port `5000` or `5173` already in use | Set `PORT=<port>` for Flask and update the proxy target/port in `frontend/vite.config.js` |
