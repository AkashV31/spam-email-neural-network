"""
train.py
--------
End-to-end training pipeline for the Spam Email Detection project.

Run with:
    python train.py

What this script does, step by step (matches the numbered pipeline in the
project brief):
    1.  Load the dataset (Enron Spam Dataset, data/enron_spam_data.csv)
    2.  Inspect the data (shape, class balance, missing values)
    3.  Handle missing values
    4.  Combine subject and body
    5.  Clean the text
    6.  Normalize the text (lowercasing etc, done inside clean_text)
    7.  Split into train / test sets (stratified, fixed random seed)
    8.  Fit the TF-IDF vectorizer ONLY on the training split
    9.  Transform train and test splits with that same fitted vectorizer
    10. Build the MLP neural network (Keras)
    11. Train the model (with EarlyStopping + class weights)
    12. Save the trained model (.keras) and the vectorizer (.joblib)
    13. Evaluate on the held-out, never-seen-during-training test set
    14. Save evaluation metrics (results/metrics.json)
    15. Generate charts (confusion matrix, accuracy/loss curves, ROC curve)

A baseline Logistic Regression model and a Multinomial Naive Bayes model
are also trained on the same TF-IDF features to compare classical ML models
against the neural network on the same task.

No numbers in this file are hardcoded — every metric printed or saved is
computed live from the model's predictions on the test set.
"""

import json
import os
import time

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from preprocess import preprocess_dataframe

# ---------------------------------------------------------------------------
# Configuration (documented, not magic numbers scattered in code)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RANDOM_SEED = 42
DATA_PATH = os.path.join(BASE_DIR, "data", "enron_spam_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

TEST_SIZE = 0.2               # 80/20 train/test split
MAX_TFIDF_FEATURES = 5000     # Keeps model compact and fast to train on CPU
NGRAM_RANGE = (1, 2)          # unigrams + bigrams (e.g. "click" and "click here")

# MLP architecture
HIDDEN_1_UNITS = 128
HIDDEN_2_UNITS = 64
DROPOUT_RATE = 0.3
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


def log_section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------------------------
log_section("STEP 1-2: Load & inspect dataset")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at '{DATA_PATH}'.\n"
        "Download the Enron Spam Dataset (Subject, Message, Spam/Ham columns) "
        "and place it at backend/data/enron_spam_data.csv.\n"
        "See README.md -> 'Dataset Setup' for the exact source and instructions."
    )

raw_df = pd.read_csv(DATA_PATH)
required_cols = {"Subject", "Message", "Spam/Ham"}
missing_cols = required_cols - set(raw_df.columns)
if missing_cols:
    raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

print(f"Loaded dataset with shape: {raw_df.shape}")
print(f"Columns: {raw_df.columns.tolist()}")
print("\nMissing values per column:")
print(raw_df.isna().sum())
print("\nClass balance (Spam/Ham):")
print(raw_df["Spam/Ham"].value_counts())
print(f"\nSpam ratio: {(raw_df['Spam/Ham'].astype(str).str.lower() == 'spam').mean():.2%}")

# ---------------------------------------------------------------------------
# 3-6. Handle missing values, combine subject+body, clean & normalize text
# ---------------------------------------------------------------------------
log_section("STEP 3-6: Handle missing values, combine & clean text")

df = preprocess_dataframe(raw_df, subject_col="Subject", body_col="Message")
df["label"] = (df["Spam/Ham"].str.lower() == "spam").astype(int)  # spam=1, ham=0

print(f"Rows after cleaning: {len(df)}")
print(f"Example cleaned text: {df['text_clean'].iloc[0][:120]}...")
print(f"\nFinal class balance after cleaning:")
print(df["label"].value_counts().rename({0: "ham", 1: "spam"}))

# ---------------------------------------------------------------------------
# 7. Train / test split (stratified so both splits keep the same spam ratio)
# ---------------------------------------------------------------------------
log_section("STEP 7: Train / test split")

X_text = df["text_clean"].values
y = df["label"].values

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=y,
)

print(f"Train size: {len(X_train_text)}  | Test size: {len(X_test_text)}")
print(f"Train spam ratio: {y_train.mean():.2%}  | Test spam ratio: {y_test.mean():.2%}")

# ---------------------------------------------------------------------------
# 8-9. Fit TF-IDF ONLY on training data, then transform both splits
#      (this avoids data leakage from the test set into the vocabulary /
#       IDF weights)
# ---------------------------------------------------------------------------
log_section("STEP 8-9: TF-IDF vectorization (fit on TRAIN only)")

vectorizer = TfidfVectorizer(
    max_features=MAX_TFIDF_FEATURES,
    ngram_range=NGRAM_RANGE,
    stop_words="english",
    sublinear_tf=True,
)

X_train_tfidf = vectorizer.fit_transform(X_train_text)   # fit + transform on TRAIN
X_test_tfidf = vectorizer.transform(X_test_text)         # transform ONLY on TEST

print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
print(f"Train TF-IDF matrix shape: {X_train_tfidf.shape}")
print(f"Test  TF-IDF matrix shape: {X_test_tfidf.shape}")

# Keras dense layers need dense numpy arrays, not sparse matrices.
X_train_dense = X_train_tfidf.toarray().astype("float32")
X_test_dense = X_test_tfidf.toarray().astype("float32")

# ---------------------------------------------------------------------------
# Class weights (dataset is close to balanced for Enron, but we compute
# this generically so the pipeline is robust to imbalanced datasets too)
# ---------------------------------------------------------------------------
class_weights_array = compute_class_weight(
    class_weight="balanced", classes=np.array([0, 1]), y=y_train
)
class_weight_dict = {0: class_weights_array[0], 1: class_weights_array[1]}
print(f"\nComputed class weights (for imbalance handling): {class_weight_dict}")

# ---------------------------------------------------------------------------
# 10. Build the MLP neural network
# ---------------------------------------------------------------------------
log_section("STEP 10: Build MLP neural network")

model = keras.Sequential(
    [
        keras.Input(shape=(X_train_dense.shape[1],), name="tfidf_input"),
        layers.Dense(HIDDEN_1_UNITS, activation="relu", name="hidden_layer_1"),
        layers.Dense(HIDDEN_2_UNITS, activation="relu", name="hidden_layer_2"),
        layers.Dropout(DROPOUT_RATE, name="dropout"),
        layers.Dense(1, activation="sigmoid", name="output_layer"),
    ],
    name="spam_detection_mlp",
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
        keras.metrics.AUC(name="auc"),
    ],
)

model.summary()

# ---------------------------------------------------------------------------
# 11. Train the model
# ---------------------------------------------------------------------------
log_section("STEP 11: Train the model")

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
)

start_time = time.time()
history = model.fit(
    X_train_dense,
    y_train,
    validation_split=0.1,          # carve out 10% of TRAIN for validation
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weight_dict,
    callbacks=[early_stopping],
    verbose=2,
)
training_time_sec = time.time() - start_time
actual_epochs_run = len(history.history["loss"])
print(f"\nTraining finished in {training_time_sec:.1f}s over {actual_epochs_run} epochs "
      f"(early stopping {'triggered' if actual_epochs_run < EPOCHS else 'not triggered'}).")

# ---------------------------------------------------------------------------
# 12. Save the trained model and vectorizer
# ---------------------------------------------------------------------------
log_section("STEP 12: Save model & vectorizer")

model_path = os.path.join(MODEL_DIR, "spam_model.keras")
vectorizer_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")

model.save(model_path)
joblib.dump(vectorizer, vectorizer_path)

print(f"Saved model to: {model_path}")
print(f"Saved vectorizer to: {vectorizer_path}")

# ---------------------------------------------------------------------------
# 13. Evaluate on the held-out TEST set (never seen during training)
# ---------------------------------------------------------------------------
log_section("STEP 13: Evaluate on unseen test data")

y_pred_proba = model.predict(X_test_dense, verbose=0).ravel()
y_pred = (y_pred_proba >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_pred_proba)
cm = confusion_matrix(y_test, y_pred)

print(f"Neural Network - Test Accuracy : {acc:.4f}")
print(f"Neural Network - Test Precision: {prec:.4f}")
print(f"Neural Network - Test Recall   : {rec:.4f}")
print(f"Neural Network - Test F1-score : {f1:.4f}")
print(f"Neural Network - Test ROC-AUC  : {roc_auc:.4f}")
print(f"Confusion matrix:\n{cm}")

# ---------------------------------------------------------------------------
# Baseline models (Logistic Regression + Multinomial Naive Bayes) on the
# SAME TF-IDF features, so we can compare "classical ML" vs "neural net"
# ---------------------------------------------------------------------------
log_section("Baseline models (for comparison)")

baseline_results = {}

logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)
logreg.fit(X_train_tfidf, y_train)
lr_pred = logreg.predict(X_test_tfidf)
lr_proba = logreg.predict_proba(X_test_tfidf)[:, 1]
baseline_results["logistic_regression"] = {
    "accuracy": accuracy_score(y_test, lr_pred),
    "precision": precision_score(y_test, lr_pred, zero_division=0),
    "recall": recall_score(y_test, lr_pred, zero_division=0),
    "f1_score": f1_score(y_test, lr_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_test, lr_proba),
}
print("Logistic Regression:", json.dumps(baseline_results["logistic_regression"], indent=2))

nb = MultinomialNB()
nb.fit(X_train_tfidf, y_train)
nb_pred = nb.predict(X_test_tfidf)
nb_proba = nb.predict_proba(X_test_tfidf)[:, 1]
baseline_results["naive_bayes"] = {
    "accuracy": accuracy_score(y_test, nb_pred),
    "precision": precision_score(y_test, nb_pred, zero_division=0),
    "recall": recall_score(y_test, nb_pred, zero_division=0),
    "f1_score": f1_score(y_test, nb_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_test, nb_proba),
}
print("Multinomial Naive Bayes:", json.dumps(baseline_results["naive_bayes"], indent=2))

# ---------------------------------------------------------------------------
# 14. Save evaluation metrics
# ---------------------------------------------------------------------------
log_section("STEP 14: Save evaluation metrics")

metrics = {
    "generated_at": pd.Timestamp.now().isoformat(),
    "dataset": {
        "name": "Enron Spam Dataset",
        "total_rows_raw": int(len(raw_df)),
        "total_rows_after_cleaning": int(len(df)),
        "train_size": int(len(X_train_text)),
        "test_size": int(len(X_test_text)),
        "spam_ratio_overall": float(df["label"].mean()),
    },
    "tfidf": {
        "max_features": MAX_TFIDF_FEATURES,
        "ngram_range": list(NGRAM_RANGE),
        "vocabulary_size": len(vectorizer.vocabulary_),
    },
    "neural_network": {
        "architecture": [
            f"Input ({X_train_dense.shape[1]} TF-IDF features)",
            f"Dense({HIDDEN_1_UNITS}, relu)",
            f"Dense({HIDDEN_2_UNITS}, relu)",
            f"Dropout({DROPOUT_RATE})",
            "Dense(1, sigmoid)",
        ],
        "epochs_configured": EPOCHS,
        "epochs_run": actual_epochs_run,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "loss_function": "binary_crossentropy",
        "training_time_seconds": round(training_time_sec, 2),
        "test_accuracy": float(acc),
        "test_precision": float(prec),
        "test_recall": float(rec),
        "test_f1_score": float(f1),
        "test_roc_auc": float(roc_auc),
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
    },
    "baseline_models": baseline_results,
    "history": {
        "loss": [float(v) for v in history.history["loss"]],
        "val_loss": [float(v) for v in history.history["val_loss"]],
        "accuracy": [float(v) for v in history.history["accuracy"]],
        "val_accuracy": [float(v) for v in history.history["val_accuracy"]],
    },
}

metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
print(f"Saved metrics to: {metrics_path}")

# Also save a metadata.json inside model/ describing the model for the
# /api/model-info endpoint (kept separate from results/metrics.json which
# is more "evaluation report" focused).
metadata = {
    "model_name": "MLP Neural Network (TF-IDF + Dense layers)",
    "framework": "TensorFlow / Keras",
    "input_features": X_train_dense.shape[1],
    "architecture": metrics["neural_network"]["architecture"],
    "trained_on": metrics["generated_at"],
    "dataset": metrics["dataset"],
    "tfidf": metrics["tfidf"],
}
with open(os.path.join(MODEL_DIR, "metadata.json"), "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)
print(f"Saved model metadata to: {os.path.join(MODEL_DIR, 'metadata.json')}")

# ---------------------------------------------------------------------------
# 15. Generate charts
# ---------------------------------------------------------------------------
log_section("STEP 15: Generate charts")

plt.style.use("dark_background")

# --- Confusion matrix ---
fig, ax = plt.subplots(figsize=(5, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["HAM", "SPAM"])
disp.plot(ax=ax, cmap="Purples", colorbar=False)
ax.set_title("Confusion Matrix - Neural Network (Test Set)")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
plt.close(fig)

# --- Accuracy curve ---
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(history.history["accuracy"], label="Train Accuracy", color="#6366F1")
ax.plot(history.history["val_accuracy"], label="Validation Accuracy", color="#22D3EE")
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
ax.set_title("Training vs Validation Accuracy")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "accuracy_curve.png"), dpi=150)
plt.close(fig)

# --- Loss curve ---
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(history.history["loss"], label="Train Loss", color="#6366F1")
ax.plot(history.history["val_loss"], label="Validation Loss", color="#F87171")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss (Binary Crossentropy)")
ax.set_title("Training vs Validation Loss")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "loss_curve.png"), dpi=150)
plt.close(fig)

# --- ROC curve ---
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(fpr, tpr, color="#6366F1", label=f"ROC curve (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random guess")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve - Neural Network")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"), dpi=150)
plt.close(fig)

print(f"Saved charts to: {RESULTS_DIR}/")

log_section("DONE. Model, vectorizer, metrics and charts are ready.")
print("Start the API with: python app.py")
