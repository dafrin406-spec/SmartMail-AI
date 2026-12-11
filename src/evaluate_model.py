"""Model evaluation module for SmartMail AI."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.preprocessing import redact_sensitive_preview
from utils.metrics import compute_classification_metrics, get_model_score_vector


def evaluate_pipeline(
    model_name: str,
    pipeline: Any,
    X_test,
    y_test,
) -> Dict[str, Any]:
    """Evaluate a fitted Scikit-learn pipeline on a test dataset."""
    y_pred = pipeline.predict(X_test)
    y_scores = get_model_score_vector(pipeline, X_test)
    metrics = compute_classification_metrics(y_test, y_pred, y_scores=y_scores)
    metrics["model_name"] = model_name
    return metrics


def collect_error_examples(
    pipeline: Any,
    test_df: pd.DataFrame,
    text_col: str = "clean_text",
    raw_col: str = "raw_text",
    label_col: str = "label",
    limit_per_type: int = 5,
) -> Dict[str, List[Dict[str, str]]]:
    """Collect real misclassified test examples (FP and FN) with sensitive content redacted."""
    y_true = test_df[label_col].to_numpy()
    y_pred = pipeline.predict(test_df[text_col])

    fp_examples: List[Dict[str, str]] = []
    fn_examples: List[Dict[str, str]] = []

    for idx, (actual, pred) in enumerate(zip(y_true, y_pred)):
        if actual == pred:
            continue
        row = test_df.iloc[idx]
        subject = redact_sensitive_preview(str(row.get("subject", "")), max_len=120)
        preview = redact_sensitive_preview(str(row.get(raw_col, "")), max_len=240)
        entry = {
            "subset": str(row.get("subset", "unknown")),
            "subject": subject or "(No Subject)",
            "preview": preview,
            "actual": "SPAM" if actual == 1 else "NOT SPAM",
            "predicted": "SPAM" if pred == 1 else "NOT SPAM",
        }
        if actual == 0 and pred == 1 and len(fp_examples) < limit_per_type:
            fp_examples.append(entry)
        elif actual == 1 and pred == 0 and len(fn_examples) < limit_per_type:
            fn_examples.append(entry)

        if len(fp_examples) >= limit_per_type and len(fn_examples) >= limit_per_type:
            break

    return {
        "false_positives": fp_examples,
        "false_negatives": fn_examples,
    }
