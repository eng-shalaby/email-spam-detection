# Dataset

## Source

**Spam/Ham email dataset** — Enron-based email corpus, 5,171 emails.

- Primary URL: https://raw.githubusercontent.com/MSc-AI/SpamEmail/main/spam_ham_dataset.csv
- Fallback mirror (identical file): https://raw.githubusercontent.com/kristinlussi/DATA_607/main/Project4/spam_ham_dataset.csv
- Original corpus: the Enron Email Dataset (https://www.cs.cmu.edu/~enron/), as
  repackaged for spam classification on Kaggle ("Spam Mails Dataset",
  https://www.kaggle.com/datasets/venky73/spam-mails-dataset).
- Size: about 5.2 MB, 5,171 rows.
- License: the repackaged CSV is distributed publicly for research/educational
  use. The underlying Enron corpus was released for research purposes. No
  personal data was added by this project; the file contains email text that
  was already public as part of the Enron corpus.

## Schema

| Column | Description |
| --- | --- |
| (unnamed) | Original row id from the source file. |
| `label` | `ham` (legitimate) or `spam`. |
| `text` | Full email text, including a `Subject:` header line. |
| `label_num` | `0` = ham, `1` = spam. |

Class balance (after cleaning): about 71% ham / 29% spam. Exact counts are
printed by `src/train.py` and recorded in `results/metrics.json`.

## Download

```bash
python -m data.download_data
```

This saves the file to `data/raw/spam_ham_dataset.csv` (git-ignored).
If the download fails, training falls back to `data/sample.csv`, a small
hand-written sample bundled with the project, and clearly logs that the
fallback was used. The fallback is for smoke-testing only and is not a
substitute for the real dataset.
