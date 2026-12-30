"""Shared binary classification evaluation metrics for early ransomware detection."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_fpr_at_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 0.95,
) -> float:
    """Compute False Positive Rate at the lowest threshold achieving >= target_recall.

    Returns ``1.0`` if the target recall cannot be achieved cleanly or if only one
    class is present.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = np.where(tpr >= target_recall)[0]
    if len(idx) == 0:
        return 1.0
    return float(fpr[idx[0]])


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute standard security-focused binary classification metrics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    y_pred = (yp >= threshold).astype(np.int64)

    has_both = len(np.unique(yt)) == 2
    return {
        "accuracy": float(accuracy_score(yt, y_pred)),
        "recall": float(recall_score(yt, y_pred, zero_division=0)),
        "precision": float(precision_score(yt, y_pred, zero_division=0)),
        "f1": float(f1_score(yt, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(yt, yp)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(yt, yp)) if has_both else float("nan"),
        "fpr_at_95_recall": compute_fpr_at_recall(yt, yp, target_recall=0.95),
    }


def summarize_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate per-fold metric dictionaries into mean and std."""
    if not fold_metrics:
        return {}
    keys = list(fold_metrics[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.asarray([m[k] for m in fold_metrics], dtype=np.float64)
        summary[k] = {
            "mean": float(np.nanmean(vals)),
            "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary
