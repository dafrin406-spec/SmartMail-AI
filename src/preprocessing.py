"""Consistent text preprocessing pipeline shared across training and inference."""

from __future__ import annotations

import html
import re
from typing import Iterable, List, Optional

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
import warnings

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Common English stopwords kept self-contained so inference works offline
# even if NLTK corpora have not been downloaded yet; optionally merged with NLTK.
_BASE_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
    "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "you", "your", "yours", "yourself", "yourselves",
}

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_ADDR_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_TAG_HINT_RE = re.compile(
    r"<(?:html|body|div|p|br|table|tr|td|th|span|font|a|img|head|style|script|ul|ol|li|h[1-6])\b",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(r"[$€£¥]")
_LONG_NUMBER_RE = re.compile(r"\b\d{3,}\b")
_NON_WORD_RE = re.compile(r"[^a-z0-9_\s!?$]")
_MULTISPACE_RE = re.compile(r"\s+")


def get_stopwords() -> set[str]:
    """Return English stopwords, augmenting base list with NLTK if available locally."""
    words = set(_BASE_STOPWORDS)
    try:
        from nltk.corpus import stopwords as nltk_stopwords

        words.update(nltk_stopwords.words("english"))
    except Exception:
        pass
    # Keep negation words because they carry critical intent in legitimate emails
    words.difference_update({"not", "no", "nor", "never", "neither"})
    return words


def strip_html_markup(text: str) -> str:
    """Remove residual HTML markup and unescape HTML entities safely."""
    if not text:
        return ""
    if _HTML_TAG_HINT_RE.search(text):
        try:
            soup = BeautifulSoup(text[:300_000], "lxml")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            text = soup.get_text(separator=" ")
        except Exception:
            text = _HTML_TAG_RE.sub(" ", text)
    return html.unescape(text)


def combine_subject_and_body(subject: Optional[str], body: Optional[str]) -> str:
    """Combine email subject and body consistently while preserving subject signal."""
    subj = (subject or "").strip()
    content = (body or "").strip()
    if subj and content:
        return f"Subject: {subj}\n{content}"
    if subj:
        return f"Subject: {subj}"
    return content


def clean_email_text(
    text: str,
    remove_stopwords: bool = False,
    stopwords_set: Optional[set[str]] = None,
) -> str:
    """Normalize email text while preserving discriminative spam/ham tokens.

    Preserves semantic markers (URLs -> url_token, emails -> email_token,
    currency signs -> currency_token, long numeric sequences -> num_token)
    instead of discarding useful signals.
    """
    if not text or not isinstance(text, str):
        return ""

    cleaned = strip_html_markup(text)
    cleaned = cleaned.lower()

    # Replace structured indicators with informative tokens rather than deleting them
    cleaned = _URL_RE.sub(" url_token ", cleaned)
    cleaned = _EMAIL_ADDR_RE.sub(" email_token ", cleaned)
    cleaned = _CURRENCY_RE.sub(" currency_token ", cleaned)
    cleaned = _LONG_NUMBER_RE.sub(" num_token ", cleaned)

    # Keep exclamation/question cues separated so TF-IDF can learn punctuation emphasis
    cleaned = cleaned.replace("!", " exclaim_token ").replace("?", " question_token ")
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()

    if remove_stopwords:
        sw = stopwords_set if stopwords_set is not None else get_stopwords()
        tokens = [tok for tok in cleaned.split() if tok not in sw and len(tok) > 1]
        return " ".join(tokens)

    return cleaned


def preprocess_corpus(
    texts: Iterable[str],
    remove_stopwords: bool = False,
) -> List[str]:
    """Apply clean_email_text uniformly over an iterable of raw email strings."""
    sw = get_stopwords() if remove_stopwords else None
    return [
        clean_email_text(t, remove_stopwords=remove_stopwords, stopwords_set=sw)
        for t in texts
    ]


def redact_sensitive_preview(text: str, max_len: int = 280) -> str:
    """Redact email addresses and phone-like digits for safe dataset previews."""
    if not text:
        return ""
    masked = _EMAIL_ADDR_RE.sub("[redacted-email]", text)
    masked = re.sub(r"\b\d{7,}\b", "[redacted-number]", masked)
    masked = _MULTISPACE_RE.sub(" ", masked).strip()
    if len(masked) > max_len:
        return masked[: max_len - 3] + "..."
    return masked
