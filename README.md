# Email Spam Detection

A professional, end-to-end machine learning project that classifies emails as **spam** or **ham** (legitimate) from their text.

Author: Mohamed Khaled Ali Shalaby (GitHub: eng-shalaby)
License: MIT

## Problem Statement

Email spam wastes time, spreads phishing and malware, and hides legitimate mail. This project builds a text classifier that, given an email subject and body, predicts whether the email is spam, with a calibrated probability and an explanation of the words that drove the decision. It is intended as a portfolio-grade, reproducible project: real public data, a clean modular codebase, compared models, tuned hyperparameters, saved artefacts, tests and a Streamlit dashboard.

## Dataset

- **Source:** Enron-based spam/ham email dataset, 5,171 emails.
- **Primary URL:** https://raw.githubusercontent.com/MSc-AI/SpamEmail/main/spam_ham_dataset.csv
- **Fallback mirror (identical file):** https://raw.githubusercontent.com/kristinlussi/DATA_607/main/Project4/spam_ham_dataset.csv
- **Original corpus:** the Enron Email Dataset (https://www.cs.cmu.edu/~enron/), repackaged for spam classification on Kaggle ("Spam Mails Dataset", https://www.kaggle.com/datasets/venky73/spam-mails-dataset).
- **Size:** about 5.2 MB, 5,171 rows after cleaning: 3,672 ham (71.0%) and 1,499 spam (29.0%).
- **Columns:** `label` (`ham` / `spam`), `text` (full email text, including a `Subject:` line), `label_num` (0 = ham, 1 = spam).
- **License:** the repackaged CSV is distributed publicly for research and educational use; the underlying Enron corpus was released for research purposes.
- **Download:** `python -m data.download_data` saves the file to `data/raw/spam_ham_dataset.csv` (git-ignored). If the download fails, training falls back to the small bundled `data/sample.csv` (20 hand-written emails, for smoke-testing only) and logs that the fallback was used. See `data/README.md`.

## Methodology

1. **Preprocessing (`src/data_preprocessing.py`):** lowercasing, HTML removal, URL and email-address removal, letters-only filtering, whitespace normalisation.
2. **Vectorisation:** TF-IDF, word 1-2 grams, 10,000 features, `min_df=2`, sublinear TF.
3. **Split:** stratified 80/20 train/test split (`random_state=42`): 4,136 train / 1,035 test.
4. **Models compared (5-fold cross-validation on the training set, F1):**
   - Logistic Regression
   - Multinomial Naive Bayes
   - Linear SVM (LinearSVC, probability-calibrated with `CalibratedClassifierCV`)
5. **Tuning:** `GridSearchCV` (3-fold, F1) on the best model by cross-validation.
6. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix and classification report on the held-out test set. Plots are saved to `results/`.

## Results

Best model: **Linear SVM (calibrated LinearSVC, C=1.0)**, selected by cross-validated F1.

### Cross-validation (5-fold F1, training set)

| Model | CV F1 (mean) | CV F1 (std) |
| --- | --- | --- |
| Logistic Regression | 0.9590 | 0.0103 |
| Multinomial Naive Bayes | 0.9245 | 0.0097 |
| Linear SVM | 0.9743 | 0.0071 |

GridSearch on the Linear SVM (C in {0.1, 1.0, 10.0}) selected C=1.0 with a 3-fold CV F1 of 0.9722.

### Held-out test set (1,035 emails: 735 ham, 300 spam)

| Metric | Value |
| --- | --- |
| Accuracy | 0.9894 |
| Precision (spam) | 0.9801 |
| Recall (spam) | 0.9833 |
| F1 (spam) | 0.9817 |
| ROC-AUC | 0.9994 |

Classification report (test set):

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| ham | 0.9932 | 0.9918 | 0.9925 | 735 |
| spam | 0.9801 | 0.9833 | 0.9817 | 300 |

All metrics were measured by running `python -m src.train` on the real dataset on 29 November 2026. Metrics are also stored in `results/metrics.json` and `results/classification_report.txt`, with plots in `results/confusion_matrix.png` and `results/roc_curve.png`.

## Project Structure

```text
email-spam-detection/
  README.md
  LICENSE
  requirements.txt
  .gitignore
  app.py                        # Streamlit dashboard (entry point)
  data/
    README.md                   # Dataset source, schema, licence
    download_data.py            # Downloads the dataset (primary + mirror)
    sample.csv                  # Small bundled fallback sample (20 emails)
    raw/
      spam_ham_dataset.csv      # Downloaded dataset (git-ignored)
  src/
    config.py                   # Paths, dataset URLs, hyperparameters
    data_preprocessing.py       # clean_text, load_dataset
    email_analysis.py           # SIEM-style header / IOC / auth / risk analysis
    train.py                    # Train, compare, tune, evaluate, save
    evaluate.py                 # Metrics, reports, confusion matrix, ROC
    predict.py                  # Single and batch prediction (CLI)
    utils.py                    # Model loading, probabilities, explanations
  models/
    best_model.joblib           # Best classifier (calibrated Linear SVM)
    tfidf_vectorizer.joblib     # Fitted TF-IDF vectorizer
    pipeline.joblib             # Full TF-IDF + classifier pipeline
    model_info.json             # Best model, params, CV and test metrics
  results/
    metrics.json
    classification_report.txt
    confusion_matrix.png
    roc_curve.png
  notebooks/
    01_exploratory_data_analysis.ipynb
  tests/
    test_smoke.py
    test_preprocessing.py
```

## Installation

```bash
git clone https://github.com/eng-shalaby/email-spam-detection.git
cd email-spam-detection
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to Train

```bash
python -m data.download_data
python -m src.train
```

This downloads the dataset if needed, trains and compares the three models, tunes the best one, evaluates it on the held-out test set, and saves the model, vectorizer, pipeline, metrics and plots. Training took about 44 seconds on the reference machine.

## How to Predict

Single email:

```bash
python -m src.predict --text "Subject: congratulations you won! Claim your $1,000,000 prize now, click here"
```

Batch CSV (a `text` column, or `subject` and `body` columns):

```bash
python -m src.predict --file emails.csv --output predictions.csv
```

## How to Run the Dashboard

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501). The dashboard loads the saved model from `models/` and does not retrain on startup. It has five pages, with a dark SOC console style:

- **SOC Investigation (default):** upload a `.eml` / `.txt` file or paste a subject and body, and inspect the email like a SIEM alert. It shows a verdict card (SPAM/HAM, spam probability, threat score 0-100, risk level Low/Medium/High/Critical), the full headers table (From, To, Subject, Date, Message-ID, Return-Path, Received chain, Reply-To), heuristic authentication checks (SPF/DKIM/DMARC presence, Reply-To mismatch, display-name spoofing - clearly labelled as heuristics, no DNS lookup), body analysis with suspicious keywords highlighted and counted by category (urgency, prize, credential, payment), indicators of compromise (URLs, domains, IPv4 addresses, email addresses, attachments with counts and tables), top TF-IDF features with contribution bars, an analysis timeline, an expandable raw email view, and analyst actions (Mark as phishing, Add to blocklist, Export report as JSON/CSV). The action buttons are visual only and make no external calls. Sample emails are bundled at `data/sample_spam.eml` and `data/sample_ham.eml`; the page also supports deep links such as `?page=soc&sample=spam` and `?page=soc&sample=ham`.
- **Single Prediction:** paste a subject and body, get Spam/Ham, the spam probability, an adjustable threshold, and the top TF-IDF features driving the decision.
- **Batch Prediction:** upload a CSV, run predictions, download the labelled file.
- **Model Performance:** test metrics, cross-validation comparison, confusion matrix and ROC curve.
- **Dataset Exploration:** class balance, email length by class, most common words and word clouds.

Screenshots of the live dashboard are in `screenshots/` (captured locally with headless Chromium from the running Streamlit app).

## Testing

```bash
python -m py_compile src/*.py app.py data/download_data.py tests/*.py
python -m pytest tests/ -v
```

`py_compile` passed on all Python files. The training pipeline ran end-to-end successfully and single-email prediction was verified manually (a prize-scam email scored a spam probability of 0.9990; a meeting email scored 0.0439).

Verification completed on 29 November 2026: `python -m pytest tests/ -v` passed 8 tests, and a headless Streamlit smoke test returned HTTP 200 on http://127.0.0.1:8502.

## Future Improvements

- Add a transformer-based classifier (for example DistilBERT) and compare it with the TF-IDF baselines.
- Add a REST API (FastAPI) alongside the Streamlit dashboard.
- Add drift monitoring: track the spam rate and feature distribution of incoming mail over time.
- Add a larger, more recent dataset and per-sender reputation features.
- Add CI (GitHub Actions) to run the tests and a training smoke test on every push.
