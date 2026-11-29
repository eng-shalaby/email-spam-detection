"""Text preprocessing and dataset loading for email spam detection."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_NON_WORD_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean a single email text for TF-IDF modelling.

    Steps: lowercase, strip HTML tags, remove URLs and email addresses,
    keep letters only, collapse whitespace.

    Args:
        text: Raw email text (may contain a ``Subject:`` header line).

    Returns:
        Cleaned, lowercased text. Empty string for non-string input.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _NON_WORD_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def extract_subject(text: str) -> str:
    """Extract the subject line from an email text, if present."""
    if not isinstance(text, str):
        return ""
    match = re.search(r"subject:\s*(.+)", text, flags=re.IGNORECASE)
    if not match:
        return ""
    return match.group(1).split("\n")[0].strip()


def load_dataset(path: Path) -> pd.DataFrame:
    """Load a spam/ham CSV into a normalised ``text`` / ``label`` frame.

    Accepted layouts:
    - ``label`` in {ham, spam} and ``text`` (this project's dataset), with
      an optional ``label_num`` column.
    - ``label`` in {0, 1} and ``text``.
    - ``Category`` / ``Message`` (the classic SMS spam layout, supported
      for reuse).

    Args:
        path: Path to the CSV file.

    Returns:
        DataFrame with columns ``text`` (raw), ``clean_text``,
        ``label`` (``ham``/``spam``) and ``label_num`` (0/1).
    """
    df = pd.read_csv(path)

    if "text" not in df.columns and "Message" in df.columns:
        df = df.rename(columns={"Message": "text"})
    if "label" not in df.columns and "Category" in df.columns:
        df = df.rename(columns={"Category": "label"})
    if "label" not in df.columns and "target" in df.columns:
        df = df.rename(columns={"target": "label"})

    if "label_num" in df.columns and "label" in df.columns:
        # Trust label_num when present; it is the canonical 0/1 encoding.
        df["label_num"] = df["label_num"].astype(int)
        df["label"] = df["label_num"].map({0: "ham", 1: "spam"})
    elif df["label"].dtype == object:
        df["label"] = df["label"].astype(str).str.strip().str.lower()
        df["label"] = df["label"].replace({"0": "ham", "1": "spam", "not-spam": "ham"})
        df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    else:
        df["label_num"] = df["label"].astype(int)
        df["label"] = df["label_num"].map({0: "ham", 1: "spam"})

    df = df.dropna(subset=["text", "label_num"])
    df = df[df["label_num"].isin([0, 1])]
    df["text"] = df["text"].astype(str)
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    return df[["text", "clean_text", "label", "label_num"]]
