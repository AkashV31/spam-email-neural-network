"""
evaluate.py
-----------
Standalone evaluation script. Loads the ALREADY TRAINED model and
vectorizer from disk (model/spam_model.keras, model/tfidf_vectorizer.joblib)
and re-runs evaluation on a fresh train/test split of the dataset.

This exists separately from train.py so you can re-check the saved model's
performance without retraining and verify that the saved artifacts reproduce
the reported metrics.

Run with:
    python evaluate.py

Note: because we re-split the data with the SAME random seed as train.py,
the test set here matches the one used at training time, so the numbers
line up with results/metrics.json.
"""

import os

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tensorflow import keras

from preprocess import preprocess_dataframe

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RANDOM_SEED = 42
DATA_PATH = os.path.join(BASE_DIR, "data", "enron_spam_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "spam_model.keras")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "tfidf_vectorizer.joblib")
TEST_SIZE = 0.2


def main():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        raise FileNotFoundError(
            "Trained model or vectorizer not found. Run 'python train.py' first."
        )
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}'. Place enron_spam_data.csv in backend/data/."
        )

    print("Loading trained model and vectorizer...")
    model = keras.models.load_model(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    print("Loading and preprocessing dataset...")
    raw_df = pd.read_csv(DATA_PATH)
    df = preprocess_dataframe(raw_df, subject_col="Subject", body_col="Message")
    df["label"] = (df["Spam/Ham"].str.lower() == "spam").astype(int)

    _, X_test_text, _, y_test = train_test_split(
        df["text_clean"].values,
        df["label"].values,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df["label"].values,
    )

    X_test_tfidf = vectorizer.transform(X_test_text).toarray().astype("float32")

    print(f"Evaluating on {len(X_test_text)} held-out test emails...\n")
    y_pred_proba = model.predict(X_test_tfidf, verbose=0).ravel()
    y_pred = (y_pred_proba >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    cm = confusion_matrix(y_test, y_pred)

    print("=" * 60)
    print("RE-EVALUATION OF SAVED MODEL")
    print("=" * 60)
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"\nConfusion Matrix [[TN, FP], [FN, TP]]:\n{cm}")
    print("\nFull classification report:")
    print(classification_report(y_test, y_pred, target_names=["HAM", "SPAM"]))


if __name__ == "__main__":
    main()
