"""Evaluation metric helpers for binary spam classification."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def get_model_score_vector(pipeline: Any, X) -> Optional[np.ndarray]:
    """Return continuous spam scores (probabilities or decision function) when available."""
    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(X)
            return np.asarray(probs[:, 1], dtype=float)
        except Exception:
            pass
    if hasattr(pipeline, "decision_function"):
        try:
            scores = pipeline.decision_function(X)
            return np.asarray(scores, dtype=float)
        except Exception:
            pass
    return None


def compute_classification_metrics(
    y_true,
    y_pred,
    y_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute standard binary classification metrics and confusion matrix breakdown."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    roc_auc: Optional[float] = None
    if y_scores is not None and len(np.unique(y_true)) == 2:
        try:
            roc_auc = float(roc_auc_score(y_true, y_scores))
        except Exception:
            roc_auc = None

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
    }
