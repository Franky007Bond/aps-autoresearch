"""Official APS Failure cost metric.

This module is part of the fixed evaluation contract. Research iterations must
not modify it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


def _binary_vector(values: Any, name: str) -> np.ndarray:
    vector = np.asarray(values).reshape(-1)
    if vector.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isin(vector, (0, 1)).all():
        raise ValueError(f"{name} must contain only binary 0/1 values")
    return vector.astype(np.int8, copy=False)


def total_cost(
    y_true: Any,
    y_pred: Any,
    cost_fp: int = 10,
    cost_fn: int = 500,
) -> int:
    """Return ``cost_fp * FP + cost_fn * FN`` for binary predictions."""
    if cost_fp < 0 or cost_fn < 0:
        raise ValueError("costs must be non-negative")
    truth = _binary_vector(y_true, "y_true")
    prediction = _binary_vector(y_pred, "y_pred")
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have the same length")

    fp = int(np.count_nonzero((truth == 0) & (prediction == 1)))
    fn = int(np.count_nonzero((truth == 1) & (prediction == 0)))
    return int(cost_fp * fp + cost_fn * fn)


def full_report(y_true: Any, y_pred: Any, y_proba: Any | None = None) -> dict[str, Any]:
    """Return the official cost plus confusion-matrix and quality statistics."""
    truth = _binary_vector(y_true, "y_true")
    prediction = _binary_vector(y_pred, "y_pred")
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have the same length")

    tp = int(np.count_nonzero((truth == 1) & (prediction == 1)))
    tn = int(np.count_nonzero((truth == 0) & (prediction == 0)))
    fp = int(np.count_nonzero((truth == 0) & (prediction == 1)))
    fn = int(np.count_nonzero((truth == 1) & (prediction == 0)))
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0

    report: dict[str, Any] = {
        "total_cost": int(10 * fp + 500 * fn),
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "tn": tn,
        "recall": float(recall),
        "precision": float(precision),
        "roc_auc": None,
    }

    if y_proba is not None:
        probability = np.asarray(y_proba, dtype=float).reshape(-1)
        if probability.shape != truth.shape:
            raise ValueError("y_proba and y_true must have the same length")
        if not np.isfinite(probability).all():
            raise ValueError("y_proba must contain only finite values")
        if np.unique(truth).size == 2:
            report["roc_auc"] = float(roc_auc_score(truth, probability))

    return report

