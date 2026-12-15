"""
utils/explain.py
-----------------
A deliberately SIMPLE, HONEST explainability helper.

Important honesty note (also surfaced to the frontend / README):
A Multi-Layer Perceptron with hidden layers and non-linear (ReLU) activations
is a non-linear model. Unlike a linear model (e.g. Logistic Regression),
you CANNOT say "this word contributed +0.4 to the decision" in a
mathematically rigorous way just by looking at TF-IDF weights, because the
hidden layers can combine, suppress, or amplify features in non-linear ways.

What we do instead, to stay honest:
    - We report which words in the user's email are PRESENT in the model's
      TF-IDF vocabulary and have the highest TF-IDF weight in THIS email.
      This tells the user "these are the words the model actually looked
      at, with the most weight in the input vector" -- NOT "these are the
      words that caused the SPAM/HAM decision".
    - The frontend copy is written carefully to reflect this distinction
      and to avoid over-claiming, per the project's explainability
      requirements.
"""

import numpy as np


def top_tfidf_terms(tfidf_vector, feature_names, top_n=8):
    """
    Given a single-row TF-IDF vector (dense or sparse) and the vectorizer's
    feature names, return the top_n terms with the highest TF-IDF weight
    in that specific email.

    Parameters
    ----------
    tfidf_vector : np.ndarray of shape (n_features,)
    feature_names : array-like of shape (n_features,)
    top_n : int

    Returns
    -------
    list[dict] : [{"term": "free", "weight": 0.42}, ...] sorted descending
                 by weight. Terms with zero weight are excluded.
    """
    vector = np.asarray(tfidf_vector).ravel()
    if vector.size == 0:
        return []

    nonzero_idx = np.nonzero(vector)[0]
    if nonzero_idx.size == 0:
        return []

    # Sort nonzero indices by weight descending
    sorted_idx = nonzero_idx[np.argsort(vector[nonzero_idx])[::-1]]
    top_idx = sorted_idx[:top_n]

    return [
        {"term": str(feature_names[i]), "weight": round(float(vector[i]), 4)}
        for i in top_idx
    ]
