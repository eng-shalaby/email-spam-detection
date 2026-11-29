"""Streamlit dashboard for Email Spam Detection.

Pages:
- Single Prediction: paste a subject and body, get Spam/Ham with a
  probability and the top TF-IDF features driving the decision.
- Batch Prediction: upload a CSV with a ``text`` column (or ``subject``
  and ``body``) and download labelled predictions.
- Model Performance: test metrics, confusion matrix and ROC curve.
- Dataset Exploration: class balance, email length and top words.

The dashboard loads the saved model from models/ and never retrains.
Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    CONFUSION_MATRIX_PATH,
    METRICS_PATH,
    MODEL_INFO_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
    ROC_CURVE_PATH,
    SAMPLE_DATA_PATH,
)
from src.data_preprocessing import clean_text, load_dataset
from src.predict import predict_batch, predict_text
from src.utils import load_artifacts

st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="Email",
    layout="wide",
)


@st.cache_resource
def get_artifacts():
    """Load the trained model and vectorizer once per session."""
    return load_artifacts()


@st.cache_data
def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_model_info() -> dict | None:
    if MODEL_INFO_PATH.exists():
        return json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_exploration_data() -> pd.DataFrame | None:
    path = RAW_DATA_PATH if RAW_DATA_PATH.exists() else SAMPLE_DATA_PATH
    if not path.exists():
        return None
    try:
        return load_dataset(path)
    except Exception:
        return None


def page_single_prediction() -> None:
    st.header("Single Email Prediction")
    st.write("Paste an email subject and body. The model returns Spam or Ham, "
             "a spam probability, and the words that most influenced the decision.")
    artifacts = get_artifacts()
    if artifacts is None:
        st.warning("No trained model found. Run `python -m src.train` first, "
                   "then restart this dashboard.")
        return

    subject = st.text_input("Subject", placeholder="e.g. Congratulations, you have won $1,000,000")
    body = st.text_area("Body", height=180,
                        placeholder="Paste the full email body here...")
    threshold = st.slider("Spam threshold", 0.0, 1.0, 0.5, 0.05,
                          help="Emails with a spam probability at or above this value are labelled Spam.")

    if st.button("Classify Email", type="primary"):
        text = f"Subject: {subject}\n{body}".strip()
        if not text or text == "Subject:":
            st.warning("Please enter a subject or a body first.")
            return
        result = predict_text(text)
        proba = result["spam_probability"]
        label = "spam" if proba >= threshold else "ham"
        if label == "spam":
            st.error(f"**Prediction: SPAM** — spam probability {proba:.2%}")
        else:
            st.success(f"**Prediction: HAM** — spam probability {proba:.2%}")
        st.progress(min(max(proba, 0.0), 1.0))
        st.metric("Spam probability", f"{proba:.2%}")
        st.metric("Model label (threshold 0.5)", result["label"].upper())
        if result["top_features"]:
            st.subheader("Top features pushing towards spam")
            feat_df = pd.DataFrame(
                result["top_features"], columns=["Feature", "Contribution"]
            )
            st.dataframe(feat_df, use_container_width=True)
            st.bar_chart(feat_df.set_index("Feature"))


def page_batch_prediction() -> None:
    st.header("Batch Prediction")
    st.write("Upload a CSV with a `text` column, or `subject` and `body` columns. "
             "Download the file with `prediction` and `spam_probability` added.")
    artifacts = get_artifacts()
    if artifacts is None:
        st.warning("No trained model found. Run `python -m src.train` first.")
        return
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is None:
        st.info("No file uploaded yet. You can try the bundled sample from data/sample.csv.")
        return
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the CSV file: {exc}")
        return
    st.write(f"Loaded {len(df)} rows.")
    st.dataframe(df.head(), use_container_width=True)
    if st.button("Run Batch Prediction", type="primary"):
        try:
            out = predict_batch(df)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return
        st.success("Batch prediction complete.")
        st.dataframe(out.head(20), use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Predicted spam", int((out["prediction"] == "spam").sum()))
        with col2:
            st.metric("Predicted ham", int((out["prediction"] == "ham").sum()))
        st.download_button(
            "Download predictions (CSV)",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )


def page_performance() -> None:
    st.header("Model Performance")
    metrics = load_metrics()
    info = load_model_info()
    if metrics is None:
        st.warning("No metrics found. Run `python -m src.train` first.")
        return
    if info:
        st.write(f"Best model: **{info.get('best_model', 'unknown')}** "
                 f"— best parameters: `{info.get('best_params', {})}`")
        cv = info.get("cv_results", {})
        if cv:
            cv_df = pd.DataFrame.from_dict(cv, orient="index")
            st.subheader("Cross-validation (5-fold F1, training set)")
            st.dataframe(cv_df, use_container_width=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
    col2.metric("Precision", f"{metrics['precision']:.4f}")
    col3.metric("Recall", f"{metrics['recall']:.4f}")
    col4.metric("F1 Score", f"{metrics['f1']:.4f}")
    col5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    st.write(f"Test set size: {metrics.get('n_test', 'unknown')} emails.")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Confusion Matrix")
        if CONFUSION_MATRIX_PATH.exists():
            st.image(str(CONFUSION_MATRIX_PATH), use_column_width=True)
        else:
            st.info("Confusion matrix plot not found. Run training first.")
    with col_b:
        st.subheader("ROC Curve")
        if ROC_CURVE_PATH.exists():
            st.image(str(ROC_CURVE_PATH), use_column_width=True)
        else:
            st.info("ROC curve plot not found. Run training first.")


def page_exploration() -> None:
    st.header("Dataset Exploration")
    df = load_exploration_data()
    if df is None:
        st.warning("Dataset not found. Run `python -m data.download_data` first.")
        return
    st.write(f"Loaded **{len(df)}** emails.")
    counts = df["label"].value_counts()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Ham emails", int(counts.get("ham", 0)))
    with col2:
        st.metric("Spam emails", int(counts.get("spam", 0)))
    st.subheader("Class distribution")
    st.bar_chart(counts)

    df = df.copy()
    df["char_length"] = df["text"].str.len()
    df["word_count"] = df["clean_text"].str.split().str.len()
    st.subheader("Email length by class")
    st.dataframe(
        df.groupby("label")[["char_length", "word_count"]].describe().round(1),
        use_container_width=True,
    )

    st.subheader("Most common words")
    from collections import Counter

    for label in ("spam", "ham"):
        words = " ".join(df.loc[df["label"] == label, "clean_text"]).split()
        common = Counter(words).most_common(15)
        common_df = pd.DataFrame(common, columns=["Word", "Count"])
        st.write(f"**{label.capitalize()}**")
        st.dataframe(common_df, use_container_width=True)

    try:
        from wordcloud import WordCloud

        st.subheader("Word clouds")
        col_a, col_b = st.columns(2)
        for col, label in ((col_a, "spam"), (col_b, "ham")):
            text = " ".join(df.loc[df["label"] == label, "clean_text"])
            wc = WordCloud(width=600, height=300, background_color="white").generate(text)
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            ax.set_title(label.capitalize())
            with col:
                st.pyplot(fig)
    except Exception:
        st.info("WordCloud is not available in this environment.")


def main() -> None:
    st.sidebar.title("Email Spam Detection")
    st.sidebar.write("TF-IDF + classic ML classifiers for email spam detection.")
    if MODEL_PATH.exists():
        st.sidebar.success("Trained model loaded.")
    else:
        st.sidebar.warning("No trained model found yet.")
    info = load_model_info()
    if info:
        st.sidebar.write(f"Best model: {info.get('best_model', 'unknown')}")
    page = st.sidebar.radio(
        "Navigate",
        ["Single Prediction", "Batch Prediction", "Model Performance", "Dataset Exploration"],
    )
    if page == "Single Prediction":
        page_single_prediction()
    elif page == "Batch Prediction":
        page_batch_prediction()
    elif page == "Model Performance":
        page_performance()
    else:
        page_exploration()


if __name__ == "__main__":
    main()
