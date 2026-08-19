"""Agent-editable APS Failure model.

Only this file is changed by research iterations. Keep both public contracts:

``run(X_train, y_train, X_val, y_val) -> dict``
    Fits on the training split, selects a threshold only from validation data,
    and returns ``y_pred``, ``y_proba``, ``notes``, and ``threshold``.

``fit_final(X_full, y_full, X_test, threshold) -> dict``
    Retrains on all 60,000 development rows without seeing test labels and
    returns test predictions using the previously selected threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42


def _build_estimator() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=18,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _minimum_cost_threshold(y_true: Any, y_proba: Any) -> tuple[float, int]:
    """Find the exact validation threshold minimizing 10*FP + 500*FN."""
    truth = np.asarray(y_true, dtype=np.int8).reshape(-1)
    probability = np.asarray(y_proba, dtype=float).reshape(-1)
    if truth.shape != probability.shape or truth.size == 0:
        raise ValueError("threshold inputs must be non-empty and have equal length")
    if not np.isin(truth, (0, 1)).all() or not np.isfinite(probability).all():
        raise ValueError("threshold inputs must be binary labels and finite probabilities")

    order = np.argsort(-probability, kind="mergesort")
    sorted_probability = probability[order]
    sorted_truth = truth[order]
    cumulative_fp = np.cumsum(sorted_truth == 0)
    cumulative_tp = np.cumsum(sorted_truth == 1)
    positives = int(np.sum(sorted_truth))

    # A threshold just above the maximum predicts every row as negative.
    best_threshold = float(np.nextafter(sorted_probability[0], np.inf))
    best_cost = 500 * positives
    group_ends = np.flatnonzero(
        np.r_[sorted_probability[:-1] != sorted_probability[1:], True]
    )
    for index in group_ends:
        fp = int(cumulative_fp[index])
        fn = positives - int(cumulative_tp[index])
        cost = 10 * fp + 500 * fn
        threshold = float(sorted_probability[index])
        if cost < best_cost or (cost == best_cost and threshold > best_threshold):
            best_cost = cost
            best_threshold = threshold
    return best_threshold, int(best_cost)


def run(X_train: Any, y_train: Any, X_val: Any, y_val: Any) -> dict[str, Any]:
    estimator = _build_estimator()
    estimator.fit(X_train, y_train)
    y_proba = estimator.predict_proba(X_val)[:, 1]
    threshold, _ = _minimum_cost_threshold(y_val, y_proba)
    y_pred = (y_proba >= threshold).astype(np.int8)
    return {
        "y_pred": y_pred,
        "y_proba": y_proba,
        "threshold": threshold,
        "notes": "Median imputation with missing indicators, balanced random forest, and exact cost threshold sweep.",
    }


def fit_final(
    X_full: Any,
    y_full: Any,
    X_test: Any,
    threshold: float,
) -> dict[str, Any]:
    """Retrain without test labels and predict once at the selected threshold."""
    estimator = _build_estimator()
    estimator.fit(X_full, y_full)
    y_proba = estimator.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= float(threshold)).astype(np.int8)
    return {"y_pred": y_pred, "y_proba": y_proba}

