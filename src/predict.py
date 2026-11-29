"""Prediction entry points: single email and batch CSV prediction.

Usage:
    python -m src.predict --text "Subject: free money ... claim your prize now"
    python -m src.predict --file emails.csv --output predictions.csv

The batch CSV must contain a ``text`` column (optionally ``subject`` and
``body``, which are combined). Output adds ``prediction`` and
``spam_probability`` columns.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import LABEL_MAP
from src.data_preprocessing import clean_text
from src.utils import load_artifacts, predict_proba_or_score, top_features


def predict_text(text: str) -> dict:
    """Predict spam/ham for one email text.

    Returns a dict with ``label``, ``label_num``, ``spam_probability``
    and ``top_features`` (features pushing the email towards spam).
    """
    artifacts = load_artifacts()
    if artifacts is None:
        raise FileNotFoundError(
            "No trained model found. Run `python -m src.train` first."
        )
    model, vectorizer = artifacts
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])
    label_num = int(model.predict(X)[0])
    proba = float(predict_proba_or_score(model, X)[0])
    return {
        "label": LABEL_MAP[label_num],
        "label_num": label_num,
        "spam_probability": proba,
        "top_features": top_features(model, vectorizer, text, top_n=10),
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``prediction`` and ``spam_probability`` columns to a frame."""
    artifacts = load_artifacts()
    if artifacts is None:
        raise FileNotFoundError(
            "No trained model found. Run `python -m src.train` first."
        )
    model, vectorizer = artifacts
    if "text" not in df.columns:
        subject = df["subject"].astype(str) if "subject" in df.columns else ""
        body = df["body"].astype(str) if "body" in df.columns else ""
        df = df.copy()
        df["text"] = (subject + "\n" + body).str.strip()
    cleaned = df["text"].astype(str).apply(clean_text)
    X = vectorizer.transform(cleaned)
    preds = model.predict(X)
    proba = predict_proba_or_score(model, X)
    out = df.copy()
    out["prediction"] = [LABEL_MAP[int(p)] for p in preds]
    out["spam_probability"] = [round(float(p), 4) for p in proba]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict spam or ham for emails.")
    parser.add_argument("--text", type=str, help="Single email text to classify.")
    parser.add_argument("--file", type=Path, help="CSV file with a text column.")
    parser.add_argument("--output", type=Path, help="Output CSV path for batch mode.")
    args = parser.parse_args()

    if args.text:
        result = predict_text(args.text)
        print(f"Prediction: {result['label'].upper()} "
              f"(spam probability: {result['spam_probability']:.4f})")
        if result["top_features"]:
            print("Top spam-indicative features:")
            for feature, value in result["top_features"]:
                print(f"  {feature}: {value:.4f}")
    elif args.file:
        df = pd.read_csv(args.file)
        out = predict_batch(df)
        output = args.output or Path("predictions.csv")
        out.to_csv(output, index=False)
        print(f"Wrote {len(out)} predictions to {output}")
        print(out["prediction"].value_counts().to_string())
    else:
        parser.error("Provide --text or --file.")


if __name__ == "__main__":
    main()
