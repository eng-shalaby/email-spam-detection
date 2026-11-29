"""Unit tests for text preprocessing."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_preprocessing import clean_text, extract_subject


def test_clean_text_lowercases_and_strips_punctuation() -> None:
    assert clean_text("Hello, WORLD!!!") == "hello world"


def test_clean_text_removes_html() -> None:
    assert "div" not in clean_text("<div>Hello</div> world")


def test_extract_subject() -> None:
    assert extract_subject("Subject: free money\nBody text here") == "free money"
    assert extract_subject("No subject here") == ""
