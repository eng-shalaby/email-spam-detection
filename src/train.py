"""Train and compare spam classifiers, tune the best one, save artefacts.

Pipeline:
1. Download the dataset if missing (falls back to data/sample.csv).
2. Load and clean the text, stratified 80/20 train/test split.
3. TF-IDF vectorisation (word 1-2 grams, 10k features, sublinear TF).
4. Compare Logistic Regression, Multinomial Naive Bayes and a calibrated
   Linear SVM with 5-fold cross-validation on the training set.
5. GridSearchCV (3-fold) on the best model by CV F1.
6. Evaluate the tuned model on the held-out test set, save metrics,
   classification report, confusion-matrix and ROC plots.
7. Save the best classifier, the TF-IDF vectorizer and the full pipeline
   as joblib files in models/.

Usage:
    python -m src.train
    python -m src.train --data data/raw/spam_ham_dataset.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.download_data import download_dataset
from src.config import (
    CV_FOLDS,
    MODEL_INFO_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PIPELINE_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SAMPLE_DATA_PATH,
    TEST_SIZE,
    TFIDF_PARAMS,
    VECTORIZER_PATH,
)
from src.data_preprocessing import load_dataset
from src.evaluate import evaluate_and_save


def resolve_dataset(data_arg: Path | None) -> tuple[Path, bool]:
    """Return the dataset path to use and whether it is the sample fallback."""
    if data_arg is not None and data_arg.exists():
        return data_arg, data_arg == SAMPLE_DATA_PATH
    if RAW_DATA_PATH.exists():
        return RAW_DATA_PATH, False
    try:
        download_dataset()
        return RAW_DATA_PATH, False
    except Exception as exc:  # noqa: BLE001 - fall back to the bundled sample
        print(f"Dataset download failed ({exc}). Falling back to data/sample.csv.")
        return SAMPLE_DATA_PATH, True


def build_models() -> dict[str, object]:
    """Return the three candidate classifiers."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, solver="liblinear", random_state=RANDOM_STATE
        ),
        "multinomial_nb": MultinomialNB(),
        "linear_svm": CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=RANDOM_STATE), cv=3
        ),
    }


PARAM_GRIDS: dict[str, dict] = {
    "logistic_regression": {"clf__C": [0.1, 1.0, 10.0]},
    "multinomial_nb": {"clf__alpha": [0.1, 0.5, 1.0]},
    "linear_svm": {"clf__estimator__C": [0.1, 1.0, 10.0]},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the spam detection models.")
    parser.add_argument("--data", type=Path, default=None, help="Path to a CSV dataset.")
    args = parser.parse_args()
    start = time.time()

    data_path, used_sample = resolve_dataset(args.data)
    print(f"Loading dataset from {data_path} (sample fallback: {used_sample})")
    df = load_dataset(data_path)
    print(f"Rows after cleaning: {len(df)}")
    print(f"Class distribution:\n{df['label'].value_counts().to_string()}")
    print(f"Spam share: {df['label_num'].mean():.3f}")

    X = df["clean_text"]
    y = df["label_num"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()
    cv_results: dict[str, dict] = {}

    for name, clf in models.items():
        pipeline = Pipeline(
            [("tfidf", TfidfVectorizer(**TFIDF_PARAMS)), ("clf", clf)]
        )
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        cv_results[name] = {
            "cv_f1_mean": float(scores.mean()),
            "cv_f1_std": float(scores.std()),
        }
        print(f"{name}: CV F1 = {scores.mean():.4f} +/- {scores.std():.4f}")

    best_name = max(cv_results, key=lambda n: cv_results[n]["cv_f1_mean"])
    print(f"Best model by CV F1: {best_name}")

    # Hyperparameter tuning for the best model only (keeps runtime reasonable).
    base_pipeline = Pipeline(
        [("tfidf", TfidfVectorizer(**TFIDF_PARAMS)), ("clf", models[best_name])]
    )
    grid = GridSearchCV(
        base_pipeline,
        PARAM_GRIDS[best_name],
        cv=3,
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    print(f"Best parameters: {grid.best_params_} (CV F1 = {grid.best_score_:.4f})")

    best_pipeline: Pipeline = grid.best_estimator_
    metrics = evaluate_and_save(best_pipeline, X_test, y_test, MODELS_DIR)

    # Save artefacts: classifier and vectorizer separately (as specified),
    # plus the full pipeline for one-line inference.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    vectorizer: TfidfVectorizer = best_pipeline.named_steps["tfidf"]
    classifier = best_pipeline.named_steps["clf"]
    joblib.dump(classifier, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(best_pipeline, PIPELINE_PATH)

    model_info = {
        "best_model": best_name,
        "best_params": {str(k): str(v) for k, v in grid.best_params_.items()},
        "cv_results": cv_results,
        "test_metrics": metrics,
        "used_sample_fallback": used_sample,
        "dataset_path": str(data_path),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "training_seconds": round(time.time() - start, 1),
    }
    MODEL_INFO_PATH.write_text(json.dumps(model_info, indent=2), encoding="utf-8")

    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved vectorizer to {VECTORIZER_PATH}")
    print(f"Saved pipeline to {PIPELINE_PATH}")
    print(f"Test metrics: {json.dumps(metrics, indent=2)}")
    print(f"Training completed in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
