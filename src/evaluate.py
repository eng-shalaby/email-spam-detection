"""Evaluation helpers: metrics, plots and reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import LABEL_NAMES
from src.utils import predict_proba_or_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """Compute the standard classification metrics for the spam class."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "support": {"ham": int((y_true == 0).sum()), "spam": int((y_true == 1).sum())},
        "n_test": int(len(y_true)),
    }


def save_classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, path: Path
) -> str:
    """Write the scikit-learn classification report to ``path`` and return it."""
    report = classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    return report


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, path: Path
) -> None:
    """Save a labelled confusion-matrix heatmap to ``path``."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix",
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, path: Path) -> None:
    """Save the ROC curve to ``path``."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, linestyle="--", label="Chance")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (ROC)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_and_save(
    model, X_test, y_test: np.ndarray, results_dir: Path
) -> dict:
    """Evaluate a model, save metrics/report/plots, and return metrics."""
    from src.config import (
        CONFUSION_MATRIX_PATH,
        METRICS_PATH,
        REPORT_PATH,
        ROC_CURVE_PATH,
    )

    y_pred = model.predict(X_test)
    y_proba = predict_proba_or_score(model, X_test)
    metrics = compute_metrics(np.asarray(y_test), np.asarray(y_pred), y_proba)
    report = save_classification_report(np.asarray(y_test), np.asarray(y_pred), REPORT_PATH)
    plot_confusion_matrix(np.asarray(y_test), np.asarray(y_pred), CONFUSION_MATRIX_PATH)
    plot_roc_curve(np.asarray(y_test), y_proba, ROC_CURVE_PATH)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(report)
    return metrics
