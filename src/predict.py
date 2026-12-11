"""Inference and explainability module for SmartMail AI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

from src.config import (
    BEST_MODEL_FILE,
    MAX_EMAIL_TEXT_CHARS,
    MODEL_FILES,
    MODEL_METADATA_PATH,
    MODEL_METRICS_PATH,
    MODELS_DIR,
)
from src.email_parser import parse_eml_file_bytes
from src.feature_extraction import get_feature_names
from src.preprocessing import clean_email_text, combine_subject_and_body

_TOKEN_LABELS = {
    "url_token": "URL / web link",
    "email_token": "email address",
    "currency_token": "currency symbol",
    "num_token": "long numeric sequence",
    "exclaim_token": "exclamation mark (!)",
    "question_token": "question mark (?)",
}


def _format_feature_label(raw_feature: str) -> str:
    """Format internal preprocessing markers into clear human-readable phrases."""
    parts = raw_feature.split()
    formatted = [_TOKEN_LABELS.get(p, p) for p in parts]
    return " ".join(formatted)


def load_evaluation_results() -> Dict[str, Any]:
    """Load saved evaluation metrics JSON."""
    if not MODEL_METRICS_PATH.exists():
        return {}
    with open(MODEL_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_training_metadata() -> Dict[str, Any]:
    """Load saved training metadata JSON."""
    if not MODEL_METADATA_PATH.exists():
        return {}
    with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_pipeline(model_name: Optional[str] = None):
    """Load either the selected best model or a specific named model pipeline."""
    if model_name is None:
        path = MODELS_DIR / BEST_MODEL_FILE
        if not path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {path}. Run `python -m src.train_model` first."
            )
        return joblib.load(path)

    if model_name not in MODEL_FILES:
        raise ValueError(f"Unknown model name: {model_name}")
    path = MODELS_DIR / MODEL_FILES[model_name]
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at {path}. Run `python -m src.train_model` first."
        )
    return joblib.load(path)


def explain_prediction_features(
    pipeline: Any,
    cleaned_text: str,
    top_k: int = 8,
) -> Dict[str, Any]:
    """Compute genuine model-specific feature contributions for a single email.

    Returns lists of terms pushing toward SPAM and terms pushing toward NOT SPAM,
    along with an explanation method description.
    """
    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    vector = vectorizer.transform([cleaned_text])
    feature_names = get_feature_names(vectorizer)

    nonzero_cols = vector.nonzero()[1]
    if len(nonzero_cols) == 0:
        return {
            "method": "No known vocabulary tokens matched",
            "spam_drivers": [],
            "legitimate_drivers": [],
        }

    spam_drivers: List[Dict[str, Any]] = []
    legitimate_drivers: List[Dict[str, Any]] = []
    method = "TF-IDF feature contribution"

    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
        method = (
            "Linear feature contribution (TF-IDF value x learned model weight)"
        )
        contributions = []
        for idx in nonzero_cols:
            fname = feature_names[idx]
            if fname.startswith("[char] "):
                continue
            tfidf_val = float(vector[0, idx])
            contrib = tfidf_val * float(weights[idx])
            contributions.append((fname, contrib, tfidf_val, float(weights[idx])))

        contributions.sort(key=lambda item: item[1], reverse=True)
        for fname, contrib, tfidf_val, weight in contributions:
            entry = {
                "term": _format_feature_label(fname),
                "raw_term": fname,
                "contribution": round(contrib, 4),
                "tfidf": round(tfidf_val, 4),
                "weight": round(weight, 4),
            }
            if contrib > 0 and len(spam_drivers) < top_k:
                spam_drivers.append(entry)

        for fname, contrib, tfidf_val, weight in reversed(contributions):
            if contrib < 0 and len(legitimate_drivers) < top_k:
                legitimate_drivers.append(
                    {
                        "term": _format_feature_label(fname),
                        "raw_term": fname,
                        "contribution": round(contrib, 4),
                        "tfidf": round(tfidf_val, 4),
                        "weight": round(weight, 4),
                    }
                )

    elif hasattr(clf, "feature_log_prob_"):
        log_odds = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        method = "Naive Bayes log-likelihood ratio (TF-IDF value x class log-odds)"
        contributions = []
        for idx in nonzero_cols:
            fname = feature_names[idx]
            tfidf_val = float(vector[0, idx])
            contrib = tfidf_val * float(log_odds[idx])
            contributions.append((fname, contrib, tfidf_val, float(log_odds[idx])))

        contributions.sort(key=lambda item: item[1], reverse=True)
        for fname, contrib, tfidf_val, weight in contributions:
            if contrib > 0 and len(spam_drivers) < top_k:
                spam_drivers.append(
                    {
                        "term": _format_feature_label(fname),
                        "raw_term": fname,
                        "contribution": round(contrib, 4),
                        "tfidf": round(tfidf_val, 4),
                        "weight": round(weight, 4),
                    }
                )
        for fname, contrib, tfidf_val, weight in reversed(contributions):
            if contrib < 0 and len(legitimate_drivers) < top_k:
                legitimate_drivers.append(
                    {
                        "term": _format_feature_label(fname),
                        "raw_term": fname,
                        "contribution": round(contrib, 4),
                        "tfidf": round(tfidf_val, 4),
                        "weight": round(weight, 4),
                    }
                )

    elif hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        method = (
            "Random Forest global Gini importance for tokens present in this email "
            "(direction is not directly signed in tree ensembles)"
        )
        present = []
        for idx in nonzero_cols:
            fname = feature_names[idx]
            tfidf_val = float(vector[0, idx])
            score = tfidf_val * float(importances[idx])
            present.append((fname, score, tfidf_val, float(importances[idx])))
        present.sort(key=lambda item: item[1], reverse=True)
        for fname, score, tfidf_val, imp in present[:top_k]:
            spam_drivers.append(
                {
                    "term": _format_feature_label(fname),
                    "raw_term": fname,
                    "contribution": round(score, 4),
                    "tfidf": round(tfidf_val, 4),
                    "weight": round(imp, 4),
                }
            )

    return {
        "method": method,
        "spam_drivers": spam_drivers,
        "legitimate_drivers": legitimate_drivers,
    }


def predict_email(
    subject: str = "",
    body: str = "",
    model_name: Optional[str] = None,
    pipeline: Any = None,
) -> Dict[str, Any]:
    """Classify a single email message and return prediction + explanation."""
    combined_raw = combine_subject_and_body(subject, body)
    if not combined_raw.strip():
        raise ValueError("Please enter an email subject or message body before analyzing.")

    if len(combined_raw) > MAX_EMAIL_TEXT_CHARS:
        combined_raw = combined_raw[:MAX_EMAIL_TEXT_CHARS]

    cleaned = clean_email_text(combined_raw, remove_stopwords=False)
    if not cleaned:
        raise ValueError(
            "Input contains no analyzable alphanumeric or textual tokens after cleaning."
        )

    if pipeline is None:
        pipeline = load_model_pipeline(model_name)

    resolved_name = model_name
    if resolved_name is None:
        meta = load_training_metadata()
        resolved_name = meta.get("best_model_name", "Selected Best Model")

    pred = int(pipeline.predict([cleaned])[0])
    label = "SPAM" if pred == 1 else "NOT SPAM"

    score_type = "Predicted Probability"
    spam_score: Optional[float] = None
    decision_margin: Optional[float] = None

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([cleaned])[0]
        spam_score = float(probs[1])
        confidence = float(probs[pred])
    elif hasattr(pipeline, "decision_function"):
        margin = float(pipeline.decision_function([cleaned])[0])
        decision_margin = round(margin, 4)
        # Logistic squashing of SVM margin for an intuitive 0-1 confidence indicator
        spam_score = 1.0 / (1.0 + math.exp(-max(min(margin, 20.0), -20.0)))
        confidence = spam_score if pred == 1 else (1.0 - spam_score)
        score_type = "Margin-Derived Confidence (LinearSVC)"
    else:
        confidence = 1.0

    word_count = len(cleaned.split())
    warnings_list: List[str] = []
    if word_count < 6:
        warnings_list.append(
            f"Very short message ({word_count} token(s)): short snippets provide limited context, "
            "which can reduce classification reliability."
        )

    explanation = explain_prediction_features(pipeline, cleaned, top_k=8)
    if not explanation["spam_drivers"] and not explanation["legitimate_drivers"]:
        warnings_list.append(
            "Few or no words in this message matched the model's trained vocabulary."
        )

    return {
        "prediction": pred,
        "label": label,
        "model_name": resolved_name,
        "confidence": round(confidence, 4),
        "spam_probability": round(spam_score, 4) if spam_score is not None else None,
        "decision_margin": decision_margin,
        "score_type": score_type,
        "word_count": word_count,
        "cleaned_preview": cleaned[:500],
        "warnings": warnings_list,
        "explanation": explanation,
        "limitation_notice": (
            "SmartMail AI is an ML text classification prototype. Highlighted words indicate "
            "statistical associations learned from training corpora, not guaranteed proof of "
            "spam or safety. Always verify sender identity, links, and attachments independently."
        ),
    }


def predict_eml_upload(
    file_bytes: bytes,
    model_name: Optional[str] = None,
    pipeline: Any = None,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Safely parse an uploaded .eml file and run spam prediction."""
    parsed = parse_eml_file_bytes(file_bytes)
    result = predict_email(
        subject=parsed.get("subject", ""),
        body=parsed.get("body", ""),
        model_name=model_name,
        pipeline=pipeline,
    )
    return parsed, result
