"""Shared helpers: model loading, scoring and feature explanation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import MODEL_PATH, PIPELINE_PATH, VECTORIZER_PATH
from src.data_preprocessing import clean_text


def load_artifacts() -> tuple[BaseEstimator, TfidfVectorizer] | None:
    """Load the saved classifier and TF-IDF vectorizer.

    Returns ``(model, vectorizer)`` or ``None`` when the files are missing.
    A saved end-to-end pipeline is also accepted: in that case the
    vectorizer step is extracted from it.
    """
    if PIPELINE_PATH.exists():
        pipeline = joblib.load(PIPELINE_PATH)
        vectorizer = pipeline.named_steps.get("tfidf")
        model = pipeline.named_steps.get("clf")
        if vectorizer is not None and model is not None:
            return model, vectorizer
    if MODEL_PATH.exists() and VECTORIZER_PATH.exists():
        return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)
    return None


def model_exists() -> bool:
    """Return True when a usable saved model is present."""
    return load_artifacts() is not None


def predict_proba_or_score(
    model: BaseEstimator, X: Any
) -> np.ndarray:
    """Return a spam probability in [0, 1] for each row of ``X``.

    Uses ``predict_proba`` when available, otherwise rescales the
    decision function with a sigmoid.
    """
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    scores = np.asarray(model.decision_function(X), dtype=float)
    return 1.0 / (1.0 + np.exp(-scores))


def top_features(
    model: BaseEstimator,
    vectorizer: TfidfVectorizer,
    text: str,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """Return the TF-IDF features that most pushed ``text`` towards spam.

    For linear models the contribution of a feature is
    ``coefficient * tfidf_value``. For other models the raw TF-IDF value
    is returned. Only features present in the text are considered.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []
    vec = vectorizer.transform([cleaned])
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    values = vec.toarray()[0]
    present = np.where(values > 0)[0]
    if len(present) == 0:
        return []

    coef = None
    base = model
    # Unwrap calibrated / pipeline-style wrappers when possible.
    for attr in ("base_estimator", "estimator"):
        if hasattr(base, attr):
            base = getattr(base, attr)
    if hasattr(base, "coef_"):
        coef = np.asarray(base.coef_).ravel()
    elif hasattr(base, "feature_log_prob_"):
        # MultinomialNB: log-probability difference spam minus ham.
        coef = np.asarray(base.feature_log_prob_[1] - base.feature_log_prob_[0])

    if coef is not None and len(coef) == len(feature_names):
        contributions = coef[present] * values[present]
    else:
        contributions = values[present]

    order = np.argsort(contributions)[::-1][:top_n]
    return [
        (str(feature_names[present[i]]), float(contributions[i]))
        for i in order
    ]


def ensure_parent(path: Path) -> None:
    """Create the parent directory of ``path`` if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
