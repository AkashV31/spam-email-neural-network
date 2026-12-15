"""
preprocess.py
--------------
Text preprocessing utilities for the Spam Email Detection project.

This module is shared by train.py (training time) and app.py (inference
time) so that the EXACT SAME cleaning steps are applied to text before it
is ever shown to the TF-IDF vectorizer or the neural network. Using a
different preprocessing pipeline at inference time than at training time
is a very common bug that silently ruins model performance, so keeping
this logic in one file is intentional.

Steps performed (in order):
    1. Handle missing / non-string values (NaN -> "")
    2. Lowercase the text
    3. Remove email headers artefacts / URLs / email addresses
    4. Remove punctuation and digits (kept as simple whitespace)
    5. Collapse multiple whitespaces
    6. Strip leading/trailing whitespace

We keep preprocessing lightweight and deterministic so both training and
inference stay easy to reason about without external NLP model dependencies.
"""

import re
import pandas as pd


# Precompile regex patterns once at import time for speed.
_URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL_PATTERN = re.compile(r"\S+@\S+")
_NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
_MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(text) -> str:
    """
    Clean a single piece of text (subject, body, or subject+body combined).

    Parameters
    ----------
    text : str | float | None
        Raw text. May be NaN (float) if coming straight from a pandas
        DataFrame with missing values, so we defensively handle that.

    Returns
    -------
    str
        Cleaned, lowercase text containing only letters and single spaces.
    """
    if text is None or pd.isna(text):
        return ""

    text = str(text)

    # 2. Lowercase
    text = text.lower()

    # 3. Remove URLs and email addresses (common spam signals that would
    #    otherwise explode the vocabulary with near-unique tokens).
    text = _URL_PATTERN.sub(" ", text)
    text = _EMAIL_PATTERN.sub(" ", text)

    # 4. Remove anything that is not a lowercase letter or whitespace
    #    (numbers, punctuation, currency symbols, etc.)
    text = _NON_ALPHA_PATTERN.sub(" ", text)

    # 5. Collapse multiple spaces/newlines/tabs into a single space
    text = _MULTI_SPACE_PATTERN.sub(" ", text)

    # 6. Strip leading / trailing whitespace
    return text.strip()


def combine_subject_body(subject, body) -> str:
    """
    Combine a subject line and an email body into one string before
    cleaning. The subject usually carries a strong spam signal
    ("FREE!!!", "URGENT", "You Won") so we keep it concatenated with
    the body rather than discarding it.
    """
    subject = "" if subject is None or pd.isna(subject) else str(subject)
    body = "" if body is None or pd.isna(body) else str(body)
    return f"{subject} {subject} {body}"
    # Duplicate the subject so short high-signal subjects are not drowned out
    # by long email bodies in the TF-IDF vector.


def preprocess_dataframe(df: pd.DataFrame, subject_col="Subject", body_col="Message") -> pd.DataFrame:
    """
    Apply the full text preprocessing pipeline to a DataFrame that has
    separate subject and body columns (as the Enron dataset does).

    Adds two new columns:
        - "text_raw"     : subject + body concatenated, uncleaned
        - "text_clean"   : fully cleaned text used for TF-IDF

    Rows where the cleaned text ends up empty (e.g. both subject and body
    were missing) are dropped, since they carry no information.
    """
    df = df.copy()

    # Handle missing values explicitly before combining text columns.
    df[subject_col] = df[subject_col].fillna("")
    df[body_col] = df[body_col].fillna("")

    df["text_raw"] = [
        combine_subject_body(s, b) for s, b in zip(df[subject_col], df[body_col])
    ]
    df["text_clean"] = df["text_raw"].apply(clean_text)

    before = len(df)
    df = df[df["text_clean"].str.len() > 0].reset_index(drop=True)
    after = len(df)
    if before != after:
        print(f"[preprocess] Dropped {before - after} rows with empty text after cleaning.")

    return df
