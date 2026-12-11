"""End-to-end training, cross-validation, evaluation, and model export for SmartMail AI."""

from __future__ import annotations

from itertools import product
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    BEST_MODEL_FILE,
    CV_FOLDS,
    MODEL_FILES,
    MODEL_METADATA_PATH,
    MODEL_METRICS_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    TEST_SIZE,
)
from src.data_loader import (
    load_enron_validation_dataframe,
    load_spamassassin_dataframe,
)
from src.evaluate_model import collect_error_examples, evaluate_pipeline
from src.feature_extraction import create_tfidf_vectorizer, get_feature_names
from src.model_comparison import compare_and_select_best

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _build_fold_vectors(
    X_train: pd.Series,
    y_train: np.ndarray,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    use_char_ngrams: bool,
) -> List[Tuple[Any, np.ndarray, Any, np.ndarray]]:
    """Fit TF-IDF strictly inside each training fold to eliminate leakage and avoid redundant refits."""
    fold_data = []
    for tr_idx, val_idx in cv_splits:
        vec = create_tfidf_vectorizer(use_char_ngrams=use_char_ngrams)
        X_tr_vec = vec.fit_transform(X_train.iloc[tr_idx])
        X_val_vec = vec.transform(X_train.iloc[val_idx])
        fold_data.append((X_tr_vec, y_train[tr_idx], X_val_vec, y_train[val_idx]))
    return fold_data


def _tune_with_precomputed_folds(
    base_estimator: Any,
    param_grid: Dict[str, List[Any]],
    fold_data: List[Tuple[Any, np.ndarray, Any, np.ndarray]],
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Evaluate every hyperparameter combo across leak-free CV folds."""
    keys = list(param_grid.keys())
    combos = [dict(zip(keys, vals)) for vals in product(*(param_grid[k] for k in keys))]

    best_params: Dict[str, Any] = {}
    best_stats: Dict[str, float] = {"mean_f1": -1.0}

    for params in combos:
        fold_f1, fold_prec, fold_rec, fold_acc = [], [], [], []
        for X_tr_vec, y_tr, X_val_vec, y_val in fold_data:
            clf = clone(base_estimator)
            clf.set_params(**params)
            clf.fit(X_tr_vec, y_tr)
            preds = clf.predict(X_val_vec)
            fold_f1.append(f1_score(y_val, preds, zero_division=0))
            fold_prec.append(precision_score(y_val, preds, zero_division=0))
            fold_rec.append(recall_score(y_val, preds, zero_division=0))
            fold_acc.append(accuracy_score(y_val, preds))

        mean_f1 = float(np.mean(fold_f1))
        if mean_f1 > best_stats["mean_f1"]:
            best_params = params
            best_stats = {
                "mean_f1": round(mean_f1, 4),
                "std_f1": round(float(np.std(fold_f1)), 4),
                "mean_precision": round(float(np.mean(fold_prec)), 4),
                "mean_recall": round(float(np.mean(fold_rec)), 4),
                "mean_accuracy": round(float(np.mean(fold_acc)), 4),
            }

    return best_params, best_stats


def _build_candidate_specs() -> List[Dict[str, Any]]:
    """Define the four ML algorithms and their training-only tuning grids."""
    return [
        {
            "name": "Multinomial Naive Bayes",
            "estimator": MultinomialNB(),
            "param_grid": {"alpha": [0.1, 0.5, 1.0]},
            "use_char_ngrams": False,
        },
        {
            "name": "Logistic Regression",
            "estimator": LogisticRegression(
                class_weight="balanced",
                max_iter=1500,
                random_state=RANDOM_SEED,
                solver="liblinear",
            ),
            "param_grid": {"C": [0.5, 1.0, 2.5]},
            "use_char_ngrams": True,
        },
        {
            "name": "Random Forest",
            "estimator": RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            "param_grid": {
                "n_estimators": [150, 200],
                "max_depth": [50, None],
            },
            "use_char_ngrams": False,
        },
        {
            "name": "LinearSVC",
            "estimator": LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_SEED,
                max_iter=4000,
            ),
            "param_grid": {"C": [0.25, 0.5, 1.0]},
            "use_char_ngrams": True,
        },
    ]


def _extract_top_global_terms(pipeline: Pipeline, top_n: int = 20) -> Dict[str, List[Dict[str, float]]]:
    """Extract top spam and legitimate features directly from the trained pipeline."""
    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = get_feature_names(vectorizer)

    # Filter to readable word/bigram features for global insights display
    readable_indices = [
        idx for idx, name in enumerate(feature_names) if not name.startswith("[char] ")
    ]

    spam_terms: List[Dict[str, float]] = []
    ham_terms: List[Dict[str, float]] = []

    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
        sorted_idx = sorted(readable_indices, key=lambda i: weights[i], reverse=True)
        for idx in sorted_idx[:top_n]:
            spam_terms.append({"term": feature_names[idx], "weight": round(float(weights[idx]), 4)})
        for idx in reversed(sorted_idx[-top_n:]):
            ham_terms.append({"term": feature_names[idx], "weight": round(float(weights[idx]), 4)})
    elif hasattr(clf, "feature_log_prob_"):
        log_diff = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        sorted_idx = sorted(readable_indices, key=lambda i: log_diff[i], reverse=True)
        for idx in sorted_idx[:top_n]:
            spam_terms.append({"term": feature_names[idx], "weight": round(float(log_diff[idx]), 4)})
        for idx in reversed(sorted_idx[-top_n:]):
            ham_terms.append({"term": feature_names[idx], "weight": round(float(log_diff[idx]), 4)})
    elif hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        sorted_idx = sorted(readable_indices, key=lambda i: importances[i], reverse=True)
        for idx in sorted_idx[:top_n]:
            spam_terms.append({"term": feature_names[idx], "weight": round(float(importances[idx]), 4)})

    return {"top_spam_terms": spam_terms, "top_legitimate_terms": ham_terms}


def train_and_evaluate_all(
    df: pd.DataFrame | None = None,
    enron_df: pd.DataFrame | None = None,
    download_if_missing: bool = True,
) -> Dict[str, Any]:
    """Train all 4 models on stratified split, evaluate fairly, and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if df is None:
        logger.info("Loading SpamAssassin Public Corpus...")
        df, dataset_stats = load_spamassassin_dataframe(download_if_missing=download_if_missing)
    else:
        dataset_stats = {}

    if enron_df is None and download_if_missing:
        logger.info("Loading Enron-Spam external validation corpus (if reachable)...")
        enron_df = load_enron_validation_dataframe(download_if_missing=True)

    # Stratified split on clean text BEFORE fitting any TF-IDF vectorizer (prevents data leakage)
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df["label"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    X_train = train_df["clean_text"]
    y_train = train_df["label"].to_numpy()
    X_test = test_df["clean_text"]
    y_test = test_df["label"].to_numpy()

    logger.info(
        "Stratified split complete -> Train: %d (%d spam, %d ham) | Test: %d (%d spam, %d ham)",
        len(train_df),
        int((y_train == 1).sum()),
        int((y_train == 0).sum()),
        len(test_df),
        int((y_test == 1).sum()),
        int((y_test == 0).sum()),
    )

    evaluation_results: List[Dict[str, Any]] = []
    trained_pipelines: Dict[str, Pipeline] = {}
    enron_results: List[Dict[str, Any]] = []

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    cv_splits = list(cv.split(X_train, y_train))

    logger.info("Precomputing leak-free 5-fold TF-IDF representations (word & word+char)...")
    fold_cache = {
        False: _build_fold_vectors(X_train, y_train, cv_splits, use_char_ngrams=False),
        True: _build_fold_vectors(X_train, y_train, cv_splits, use_char_ngrams=True),
    }

    # Pre-transform test and external validation matrices once per vectorizer variant after fitting on X_train
    fitted_vectorizers = {}
    for use_char in (False, True):
        vec = create_tfidf_vectorizer(use_char_ngrams=use_char)
        X_train_vec = vec.fit_transform(X_train)
        fitted_vectorizers[use_char] = (vec, X_train_vec)

    for spec in _build_candidate_specs():
        model_name = spec["name"]
        use_char = spec["use_char_ngrams"]
        logger.info("Tuning & training %s (%d-fold Stratified CV)...", model_name, CV_FOLDS)

        best_params, cv_stats = _tune_with_precomputed_folds(
            spec["estimator"],
            spec["param_grid"],
            fold_cache[use_char],
        )

        train_vec, X_train_vec = fitted_vectorizers[use_char]
        final_clf = clone(spec["estimator"])
        final_clf.set_params(**best_params)
        final_clf.fit(X_train_vec, y_train)

        best_pipeline = Pipeline(steps=[("tfidf", train_vec), ("clf", final_clf)])

        test_metrics = evaluate_pipeline(model_name, best_pipeline, X_test, y_test)
        test_metrics["best_params"] = best_params
        test_metrics["cv_mean_f1"] = cv_stats["mean_f1"]
        test_metrics["cv_std_f1"] = cv_stats["std_f1"]
        test_metrics["cv_mean_precision"] = cv_stats["mean_precision"]
        test_metrics["cv_mean_recall"] = cv_stats["mean_recall"]
        test_metrics["cv_mean_accuracy"] = cv_stats["mean_accuracy"]
        test_metrics["cv_folds"] = CV_FOLDS
        test_metrics["uses_char_ngrams"] = use_char

        # Persist individual trained model pipeline
        model_filename = MODEL_FILES[model_name]
        joblib.dump(best_pipeline, MODELS_DIR / model_filename)

        trained_pipelines[model_name] = best_pipeline
        evaluation_results.append(test_metrics)

        logger.info(
            "%s -> Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f | FP: %d | FN: %d",
            model_name,
            test_metrics["accuracy"],
            test_metrics["precision"],
            test_metrics["recall"],
            test_metrics["f1_score"],
            test_metrics["confusion_matrix"]["fp"],
            test_metrics["confusion_matrix"]["fn"],
        )

        # External validation on Enron-Spam (evaluated separately due to format differences)
        if enron_df is not None and len(enron_df) > 0:
            enron_metrics = evaluate_pipeline(
                model_name,
                best_pipeline,
                enron_df["clean_text"],
                enron_df["label"].to_numpy(),
            )
            enron_results.append(enron_metrics)

    best_name, best_metrics, ranked_results, justification = compare_and_select_best(
        evaluation_results
    )
    best_pipeline = trained_pipelines[best_name]

    # Save best model pipeline separately for fast app inference
    joblib.dump(best_pipeline, MODELS_DIR / BEST_MODEL_FILE)

    # Extract real global feature weights and real test error cases from best model
    top_terms = _extract_top_global_terms(best_pipeline, top_n=20)
    error_examples = collect_error_examples(best_pipeline, test_df, limit_per_type=5)

    # Also store Logistic Regression weights if best model is tree/non-linear
    lr_terms = (
        top_terms
        if best_name in ("Logistic Regression", "LinearSVC")
        else _extract_top_global_terms(trained_pipelines["Logistic Regression"], top_n=20)
    )

    payload = {
        "best_model_name": best_name,
        "selection_justification": justification,
        "ranked_models": ranked_results,
        "external_enron_validation": {
            "available": bool(enron_results),
            "record_count": int(len(enron_df)) if enron_df is not None else 0,
            "spam_count": int((enron_df["label"] == 1).sum()) if enron_df is not None else 0,
            "ham_count": int((enron_df["label"] == 0).sum()) if enron_df is not None else 0,
            "note": (
                "Enron-Spam preprocessed files differ structurally from raw RFC-2822 SpamAssassin "
                "emails (plain tokenized text without MIME/HTML headers), so Enron-Spam is evaluated "
                "separately as an external cross-domain generalization benchmark rather than mixed "
                "into training."
            ),
            "results": enron_results,
        },
        "global_insights": {
            "best_model_terms": top_terms,
            "linear_reference_terms": lr_terms,
            "error_examples": error_examples,
        },
    }

    with open(MODEL_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "train_records": int(len(train_df)),
        "test_records": int(len(test_df)),
        "train_spam": int((y_train == 1).sum()),
        "train_legitimate": int((y_train == 0).sum()),
        "test_spam": int((y_test == 1).sum()),
        "test_legitimate": int((y_test == 0).sum()),
        "best_model_name": best_name,
        "best_model_file": BEST_MODEL_FILE,
        "dataset_summary": dataset_stats.get("primary_dataset", {}),
    }

    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Selected best model: %s", best_name)
    logger.info("Artifacts saved to %s", MODELS_DIR)
    return payload


if __name__ == "__main__":
    train_and_evaluate_all(download_if_missing=True)
