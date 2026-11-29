"""Smoke tests: preprocessing, training artefacts and prediction."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MODEL_INFO_PATH, MODEL_PATH, VECTORIZER_PATH
from src.data_preprocessing import clean_text, load_dataset
from src.predict import predict_text


def test_clean_text_removes_urls_and_emails() -> None:
    cleaned = clean_text("Hello! Visit https://example.com or mail me at a@b.com NOW.")
    assert "https" not in cleaned
    assert "a@b.com" not in cleaned
    assert cleaned == cleaned.lower()
    assert clean_text("") == ""
    assert clean_text(None) == ""  # type: ignore[arg-type]


def test_sample_dataset_loads() -> None:
    from src.config import SAMPLE_DATA_PATH

    df = load_dataset(SAMPLE_DATA_PATH)
    assert set(df["label"].unique()) == {"ham", "spam"}
    assert len(df) == 20
    assert set(df.columns) == {"text", "clean_text", "label", "label_num"}


def test_model_files_exist() -> None:
    assert MODEL_PATH.exists(), "best_model.joblib is missing — run training first"
    assert VECTORIZER_PATH.exists(), "tfidf_vectorizer.joblib is missing"


def test_predict_returns_valid_label() -> None:
    result = predict_text("Congratulations! You have won $1,000,000. Click here now to claim your prize!")
    assert result["label"] in ("ham", "spam")
    assert 0.0 <= result["spam_probability"] <= 1.0
    assert isinstance(result["top_features"], list)


def test_metrics_file_is_valid() -> None:
    import json

    from src.config import METRICS_PATH

    assert METRICS_PATH.exists(), "metrics.json is missing — run training first"
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0
    assert MODEL_INFO_PATH.exists()
