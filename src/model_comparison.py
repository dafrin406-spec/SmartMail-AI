"""Model comparison and selection logic for SmartMail AI."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


def compute_selection_score(metrics: Dict[str, Any]) -> float:
    """Compute a domain-weighted selection score favoring F1 and Precision.

    In email spam detection, False Positives (legitimate mail flagged as spam)
    are especially disruptive. Therefore, Precision is weighted strongly alongside
    F1-score rather than relying on Accuracy alone.
    """
    f1 = float(metrics.get("f1_score", 0.0))
    precision = float(metrics.get("precision", 0.0))
    recall = float(metrics.get("recall", 0.0))
    return round(0.50 * f1 + 0.35 * precision + 0.15 * recall, 6)


def compare_and_select_best(
    evaluation_results: List[Dict[str, Any]],
) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]], str]:
    """Rank evaluated models and select the best model with a clear justification."""
    if not evaluation_results:
        raise ValueError("No evaluation results provided for model comparison.")

    ranked = []
    for item in evaluation_results:
        enriched = dict(item)
        enriched["selection_score"] = compute_selection_score(item)
        ranked.append(enriched)

    ranked.sort(
        key=lambda m: (
            m["selection_score"],
            m["f1_score"],
            m["precision"],
            -m["confusion_matrix"]["fp"],
        ),
        reverse=True,
    )

    best = ranked[0]
    best_name = best["model_name"]
    cm = best["confusion_matrix"]
    roc_str = f"{best['roc_auc']:.4f}" if best.get("roc_auc") is not None else "N/A"

    justification = (
        f"{best_name} was selected as the final production model based on a domain-weighted "
        f"evaluation combining F1-score (50%), Precision (35%), and Recall (15%) rather than "
        f"Accuracy alone. On the stratified held-out test set, {best_name} achieved an "
        f"F1-score of {best['f1_score']:.4f}, Precision of {best['precision']:.4f}, "
        f"Recall of {best['recall']:.4f}, Accuracy of {best['accuracy']:.4f}, and ROC-AUC of "
        f"{roc_str}, producing only {cm['fp']} false positive(s) and {cm['fn']} false negative(s)."
    )

    return best_name, best, ranked, justification
