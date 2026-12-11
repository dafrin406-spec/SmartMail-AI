"""TF-IDF feature extraction builder for SmartMail AI pipelines."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def create_tfidf_vectorizer(
    max_word_features: int = 25000,
    max_char_features: int = 8000,
    use_char_ngrams: bool = True,
    sublinear_tf: bool = True,
):
    """Create an unfitted TF-IDF vectorizer (or word+char FeatureUnion).

    Must ONLY be fitted inside training pipelines on training splits to prevent data leakage.
    """
    word_tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_word_features,
        min_df=2,
        max_df=0.95,
        sublinear_tf=sublinear_tf,
        strip_accents="unicode",
        token_pattern=r"(?u)\b[a-z0-9_]{2,}\b",
    )

    if not use_char_ngrams:
        return word_tfidf

    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        max_features=max_char_features,
        min_df=5,
        max_df=0.95,
        sublinear_tf=sublinear_tf,
    )

    return FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_tfidf),
            ("char_tfidf", char_tfidf),
        ]
    )


def get_feature_names(vectorizer) -> list[str]:
    """Extract readable feature names from a fitted TfidfVectorizer or FeatureUnion."""
    if isinstance(vectorizer, FeatureUnion):
        names: list[str] = []
        for name, trans in vectorizer.transformer_list:
            prefix = "[char] " if "char" in name else ""
            for feat in trans.get_feature_names_out():
                names.append(f"{prefix}{feat}")
        return names
    return list(vectorizer.get_feature_names_out())
