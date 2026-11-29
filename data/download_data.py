"""Download the email spam/ham dataset.

Primary source (Enron-based spam/ham, 5,171 emails, ~5.2 MB):
    https://raw.githubusercontent.com/MSc-AI/SpamEmail/main/spam_ham_dataset.csv
Fallback mirror (identical file):
    https://raw.githubusercontent.com/kristinlussi/DATA_607/main/Project4/spam_ham_dataset.csv

The file is saved to ``data/raw/spam_ham_dataset.csv``. If every URL fails
(for example, no network access), the script reports the failure and exits
non-zero; training then falls back to the bundled ``data/sample.csv``.

Usage:
    python -m data.download_data
    python data/download_data.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_URLS, RAW_DATA_PATH


def download_dataset(urls: list[str] | None = None, dest: Path | None = None) -> Path:
    """Try each URL in order and save the first successful download."""
    urls = urls or DATASET_URLS
    dest = dest or RAW_DATA_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in urls:
        try:
            print(f"Downloading dataset from {url} ...")
            request = urllib.request.Request(url, headers={"User-Agent": "email-spam-detection/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response, open(dest, "wb") as out:
                out.write(response.read())
            print(f"Saved {dest} ({dest.stat().st_size / 1_048_576:.2f} MB)")
            return dest
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            last_error = exc
            print(f"Failed: {url} ({exc})")
    raise RuntimeError(f"All dataset downloads failed. Last error: {last_error}")


if __name__ == "__main__":
    download_dataset()
