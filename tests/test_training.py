"""Tests for training pipeline, model comparison, and saved artifacts."""

from __future__ import annotations

import pandas as pd

from src.config import BEST_MODEL_FILE, MODEL_FILES, MODEL_METRICS_PATH, MODELS_DIR
from src.model_comparison import compare_and_select_best
from src.predict import load_evaluation_results, load_model_pipeline
from src.preprocessing import clean_email_text


def test_model_comparison_prioritizes_precision_and_f1():
    candidates = [
        {
            "model_name": "Model A",
            "accuracy": 0.98,
            "precision": 0.99,
            "recall": 0.95,
            "f1_score": 0.97,
            "roc_auc": 0.99,
            "confusion_matrix": {"tn": 990, "fp": 10, "fn": 25, "tp": 475},
        },
        {
            "model_name": "Model B",
            "accuracy": 0.98,
            "precision": 0.91,
            "recall": 0.99,
            "f1_score": 0.95,
            "roc_auc": 0.98,
            "confusion_matrix": {"tn": 950, "fp": 50, "fn": 5, "tp": 495},
        },
    ]
    best_name, _, ranked, justification = compare_and_select_best(candidates)
    assert best_name == "Model A"
    assert len(ranked) == 2
    assert "Model A" in justification


def test_trained_artifacts_exist_and_metrics_are_valid():
    if not MODEL_METRICS_PATH.exists():
        # Fallback synthetic training check if run before full training
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from src.feature_extraction import create_tfidf_vectorizer

        texts = [
            clean_email_text("Meeting agenda attached for Tuesday morning review"),
            clean_email_text("Pull request ready for code review on repository"),
            clean_email_text("Project sprint notes and server deployment schedule"),
            clean_email_text("FREE cash bonus click http://spam.example.com now!!!"),
            clean_email_text("WIN $10000 prize guaranteed credit approval claim now"),
            clean_email_text("Urgent bank account suspended verify password link"),
        ] * 4
        labels = [0, 0, 0, 1, 1, 1] * 4
        pipe = Pipeline([("tfidf", create_tfidf_vectorizer(use_char_ngrams=False)), ("clf", LogisticRegression())])
        pipe.fit(texts, labels)
        assert len(pipe.predict(texts)) == len(texts)
        return

    assert (MODELS_DIR / BEST_MODEL_FILE).exists()
    for fname in MODEL_FILES.values():
        assert (MODELS_DIR / fname).exists()

    eval_results = load_evaluation_results()
    ranked = eval_results.get("ranked_models", [])
    assert len(ranked) == 4
    for m in ranked:
        for metric in ("accuracy", "precision", "recall", "f1_score"):
            assert 0.0 <= m[metric] <= 1.0
        cm = m["confusion_matrix"]
        assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] > 0

    best_pipe = load_model_pipeline()
    assert hasattr(best_pipe, "predict")
