"""
app.py
------
Flask API for the Spam Email Detection project.

Loads the ALREADY TRAINED model (model/spam_model.keras) and vectorizer
(model/tfidf_vectorizer.joblib) once, at startup, and serves real
predictions over HTTP. The frontend never re-trains anything; it only
calls this API.

Run with:
    python app.py

Endpoints:
    GET  /                  Health check (plain text)
    GET  /api/health        JSON health status + whether the model is loaded
    POST /api/predict       Classify an email as SPAM or HAM
    GET  /api/metrics       Saved evaluation metrics (results/metrics.json)
    GET  /api/model-info    Model architecture & training metadata
"""

import json
import os
import traceback

import joblib
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from tensorflow import keras

from preprocess import clean_text, combine_subject_body
from utils.explain import top_tfidf_terms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODEL_PATH = os.path.join(MODEL_DIR, "spam_model.keras")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
METADATA_PATH = os.path.join(MODEL_DIR, "metadata.json")
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.json")

app = Flask(__name__)
CORS(app)  # allow the Vite dev server (different port) to call this API

# ---------------------------------------------------------------------------
# Load model & vectorizer ONCE at startup (not per-request -- that would be
# slow and is unnecessary since neither changes between requests).
# ---------------------------------------------------------------------------
model = None
vectorizer = None
feature_names = None
model_load_error = None

try:
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        model = keras.models.load_model(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        feature_names = np.array(vectorizer.get_feature_names_out())
        print(f"[startup] Model loaded from {MODEL_PATH}")
        print(f"[startup] Vectorizer loaded from {VECTORIZER_PATH} "
              f"({len(feature_names)} features)")
    else:
        model_load_error = (
            "Model or vectorizer file not found. Run 'python train.py' "
            "first to train and save the model."
        )
        print(f"[startup][WARNING] {model_load_error}")
except Exception as exc:  # noqa: BLE001 - we want to surface any load error
    model_load_error = f"Failed to load model: {exc}"
    print(f"[startup][ERROR] {model_load_error}")
    traceback.print_exc()


def model_is_ready() -> bool:
    return model is not None and vectorizer is not None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    return "Spam Email Detection API is running. See /api/health for status.", 200


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": model_is_ready(),
            "error": model_load_error if not model_is_ready() else None,
        }
    ), 200


@app.route("/api/predict", methods=["POST"])
def predict():
    # --- Model availability check --------------------------------------
    if not model_is_ready():
        return jsonify(
            {
                "success": False,
                "error": "Model is not trained/loaded yet. Run 'python train.py' "
                         "in the backend folder, then restart the API.",
            }
        ), 503

    # --- Parse & validate JSON body -------------------------------------
    if not request.is_json:
        return jsonify(
            {"success": False, "error": "Request body must be valid JSON with Content-Type: application/json."}
        ), 400

    try:
        payload = request.get_json()
    except Exception:  # noqa: BLE001
        return jsonify({"success": False, "error": "Invalid JSON in request body."}), 400

    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "Request body must be a JSON object."}), 400

    subject = payload.get("subject", "")
    body = payload.get("body", "")

    if isinstance(subject, (dict, list)) or isinstance(body, (dict, list)):
        return jsonify(
            {"success": False, "error": "Fields 'subject' and 'body' must be strings."}
        ), 400

    subject = "" if subject is None else str(subject)
    body = "" if body is None else str(body)

    if not subject.strip() and not body.strip():
        return jsonify(
            {"success": False, "error": "Both subject and body are empty. Provide at least one."}
        ), 400

    # --- Preprocess (SAME pipeline as training) --------------------------
    combined = combine_subject_body(subject, body)
    cleaned = clean_text(combined)

    if not cleaned:
        return jsonify(
            {"success": False, "error": "Input text contained no usable words after cleaning."}
        ), 400

    try:
        # --- Vectorize -----------------------------------------------
        tfidf_vector = vectorizer.transform([cleaned]).toarray().astype("float32")

        # --- Forward pass through the trained neural network ----------
        probability_spam = float(model(tfidf_vector, training=False).numpy().ravel()[0])
        label = "SPAM" if probability_spam >= 0.5 else "HAM"
        confidence = probability_spam if label == "SPAM" else (1.0 - probability_spam)

        # --- Honest, limited explainability ----------------------------
        top_terms = top_tfidf_terms(tfidf_vector[0], feature_names, top_n=8)

        return jsonify(
            {
                "success": True,
                "label": label,
                "probability": round(probability_spam, 4),   # P(spam), model's raw sigmoid output
                "confidence": round(confidence, 4),           # confidence in the predicted label
                "model": "MLP Neural Network (TF-IDF + Dense layers)",
                "top_terms": top_terms,
                "explanation_note": (
                    "These are the words from your email with the highest TF-IDF "
                    "weight, i.e. the words the model's input layer actually saw "
                    "with strong values. Because the network has non-linear hidden "
                    "layers, this list shows what the model looked at -- it is not "
                    "a mathematically exact breakdown of why it decided SPAM or HAM."
                ),
            }
        ), 200

    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return jsonify(
            {"success": False, "error": f"Unexpected server error during prediction: {exc}"}
        ), 500


@app.route("/api/metrics", methods=["GET"])
def metrics():
    if not os.path.exists(METRICS_PATH):
        return jsonify(
            {
                "success": False,
                "evaluated": False,
                "message": "Model has not been evaluated yet. Run 'python train.py' first.",
            }
        ), 200

    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return jsonify({"success": True, "evaluated": True, "metrics": data}), 200
    except Exception as exc:  # noqa: BLE001
        return jsonify({"success": False, "error": f"Could not read metrics: {exc}"}), 500


@app.route("/api/model-info", methods=["GET"])
def model_info():
    if not os.path.exists(METADATA_PATH):
        return jsonify(
            {
                "success": False,
                "message": "Model metadata not found. Run 'python train.py' first.",
            }
        ), 200

    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return jsonify({"success": True, "model_info": data}), 200
    except Exception as exc:  # noqa: BLE001
        return jsonify({"success": False, "error": f"Could not read model info: {exc}"}), 500


@app.errorhandler(404)
def not_found(_e):
    return jsonify({"success": False, "error": "Endpoint not found."}), 404


@app.errorhandler(500)
def server_error(_e):
    return jsonify({"success": False, "error": "Internal server error."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"\nStarting Flask API on http://localhost:{port}")
    print(f"Model ready: {model_is_ready()}\n")
    app.run(host="0.0.0.0", port=port, debug=debug, use_reloader=False)
