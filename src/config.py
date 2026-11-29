"""Central configuration for the Email Spam Detection project.

All paths are resolved relative to the project root so the project works
from any working directory. No absolute paths are hardcoded.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_DATA_PATH = RAW_DATA_DIR / "spam_ham_dataset.csv"
SAMPLE_DATA_PATH = DATA_DIR / "sample.csv"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
PIPELINE_PATH = MODELS_DIR / "pipeline.joblib"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"

RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_PATH = RESULTS_DIR / "metrics.json"
REPORT_PATH = RESULTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = RESULTS_DIR / "roc_curve.png"

# Primary dataset: Enron-based spam/ham email dataset (5,171 emails).
# Mirror of the same file, used as a fallback if the primary URL fails.
DATASET_URLS = [
    "https://raw.githubusercontent.com/MSc-AI/SpamEmail/main/spam_ham_dataset.csv",
    "https://raw.githubusercontent.com/kristinlussi/DATA_607/main/Project4/spam_ham_dataset.csv",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Label convention: 0 = ham (legitimate), 1 = spam.
LABEL_MAP = {0: "ham", 1: "spam"}
LABEL_NAMES = ["ham", "spam"]

TFIDF_PARAMS = {
    "max_features": 10_000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": True,
}
