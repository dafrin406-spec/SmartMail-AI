"""Dataset downloader, loader, deduplicator, and validator for SmartMail AI."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import tarfile
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

from src.config import (
    DATASET_STATS_PATH,
    ENRON_ARCHIVES,
    ENRON_BASE_URL,
    ENRON_RAW_DIR,
    ENRON_VALIDATION_PATH,
    PROCESSED_DATA_DIR,
    PROCESSED_DATASET_PATH,
    SPAMASSASSIN_ARCHIVES,
    SPAMASSASSIN_BASE_URL,
    SPAMASSASSIN_RAW_DIR,
)
from src.email_parser import parse_raw_email
from src.preprocessing import clean_email_text, combine_subject_and_body

logger = logging.getLogger(__name__)


def ensure_directories() -> None:
    """Create dataset raw and processed directories if they do not exist."""
    for directory in (SPAMASSASSIN_RAW_DIR, ENRON_RAW_DIR, PROCESSED_DATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def download_file(url: str, destination: Path, timeout: int = 60) -> Path:
    """Download a dataset archive reliably if not already cached locally."""
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    response = requests.get(url, stream=True, timeout=timeout)
    response.raise_for_status()

    with open(tmp_path, "wb") as handle:
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                handle.write(chunk)
    tmp_path.replace(destination)
    return destination


def _safe_extract_tar(archive_path: Path, extract_dir: Path) -> None:
    """Safely extract tar archive preventing path traversal."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    base = extract_dir.resolve()
    mode = "r:bz2" if archive_path.name.endswith(".bz2") else "r:gz"

    with tarfile.open(archive_path, mode) as tar:
        for member in tar.getmembers():
            member_path = (extract_dir / member.name).resolve()
            if not str(member_path).startswith(str(base)):
                raise ValueError(f"Unsafe path in archive: {member.name}")
        tar.extractall(path=extract_dir, filter="data")


def download_spamassassin_corpus() -> Dict[str, Path]:
    """Download and extract all configured SpamAssassin Public Corpus archives."""
    ensure_directories()
    extracted_dirs: Dict[str, Path] = {}

    for item in SPAMASSASSIN_ARCHIVES:
        filename = item["filename"]
        subset = item["subset"]
        archive_path = SPAMASSASSIN_RAW_DIR / filename
        subset_dir = SPAMASSASSIN_RAW_DIR / subset

        if not subset_dir.exists() or not any(subset_dir.rglob("*")):
            url = f"{SPAMASSASSIN_BASE_URL}{filename}"
            logger.info("Downloading SpamAssassin archive: %s", url)
            download_file(url, archive_path)
            logger.info("Extracting %s -> %s", archive_path.name, subset_dir)
            _safe_extract_tar(archive_path, subset_dir)

        extracted_dirs[subset] = subset_dir
    return extracted_dirs


def download_enron_corpus() -> Dict[str, Path]:
    """Download and extract Enron-Spam preprocessed archives for external validation."""
    ensure_directories()
    extracted_dirs: Dict[str, Path] = {}

    for item in ENRON_ARCHIVES:
        filename = item["filename"]
        subset = item["subset"]
        archive_path = ENRON_RAW_DIR / filename
        subset_dir = ENRON_RAW_DIR / subset

        if not subset_dir.exists() or not any(subset_dir.rglob("*.txt")):
            url = f"{ENRON_BASE_URL}{filename}"
            logger.info("Downloading Enron-Spam archive: %s", url)
            download_file(url, archive_path)
            logger.info("Extracting %s -> %s", archive_path.name, subset_dir)
            _safe_extract_tar(archive_path, subset_dir)

        extracted_dirs[subset] = subset_dir
    return extracted_dirs


def _is_valid_spamassassin_file(path: Path) -> bool:
    """Skip directories, hidden files, and SpamAssassin index 'cmds' files."""
    if not path.is_file():
        return False
    name_lower = path.name.lower()
    if name_lower == "cmds" or name_lower.startswith("."):
        return False
    return True


def load_spamassassin_dataframe(
    download_if_missing: bool = True,
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, Dict]:
    """Load, parse, validate, and deduplicate the SpamAssassin Public Corpus."""
    ensure_directories()

    if not force_rebuild and PROCESSED_DATASET_PATH.exists() and DATASET_STATS_PATH.exists():
        df = pd.read_csv(PROCESSED_DATASET_PATH, keep_default_na=False)
        stats = load_dataset_stats()
        if len(df) > 0 and stats:
            return df, stats

    if download_if_missing:
        try:
            download_spamassassin_corpus()
        except Exception as exc:
            # Check if manual files exist before failing
            has_local = any(
                (SPAMASSASSIN_RAW_DIR / item["subset"]).exists()
                for item in SPAMASSASSIN_ARCHIVES
            )
            if not has_local:
                raise RuntimeError(
                    "Unable to automatically download SpamAssassin Public Corpus from "
                    f"{SPAMASSASSIN_BASE_URL}. Error: {exc}\n"
                    "Manual instructions:\n"
                    "1. Download 20030228_easy_ham.tar.bz2, 20030228_easy_ham_2.tar.bz2, "
                    "20030228_hard_ham.tar.bz2, 20030228_spam.tar.bz2, and "
                    "20050311_spam_2.tar.bz2 from https://spamassassin.apache.org/old/publiccorpus/\n"
                    f"2. Place or extract them under: {SPAMASSASSIN_RAW_DIR}"
                ) from exc

    records: List[Dict] = []
    raw_file_count = 0
    empty_or_unreadable = 0

    for item in SPAMASSASSIN_ARCHIVES:
        subset = item["subset"]
        label = item["label"]
        subset_dir = SPAMASSASSIN_RAW_DIR / subset
        if not subset_dir.exists():
            continue

        for file_path in sorted(subset_dir.rglob("*")):
            if not _is_valid_spamassassin_file(file_path):
                continue
            raw_file_count += 1
            try:
                raw_bytes = file_path.read_bytes()
            except OSError:
                empty_or_unreadable += 1
                continue

            parsed = parse_raw_email(raw_bytes)
            combined_raw = combine_subject_and_body(parsed["subject"], parsed["body"])
            cleaned = clean_email_text(combined_raw, remove_stopwords=False)

            if not cleaned or len(cleaned) < 3:
                empty_or_unreadable += 1
                continue

            content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
            records.append(
                {
                    "source_dataset": "SpamAssassin Public Corpus",
                    "subset": subset,
                    "filename": file_path.name,
                    "subject": parsed["subject"],
                    "body": parsed["body"],
                    "raw_text": combined_raw,
                    "clean_text": cleaned,
                    "has_html": parsed["has_html"] == "true",
                    "char_length": len(combined_raw),
                    "word_count": len(cleaned.split()),
                    "label": int(label),
                    "label_name": "SPAM" if label == 1 else "NOT SPAM",
                    "content_hash": content_hash,
                }
            )

    if not records:
        raise FileNotFoundError(
            f"No SpamAssassin email records found in {SPAMASSASSIN_RAW_DIR}."
        )

    df = pd.DataFrame(records)
    before_dedup = len(df)
    missing_values_before = int(df[["subject", "body", "clean_text", "label"]].isna().sum().sum())

    # Deduplicate using normalized text hash while keeping first occurrence deterministically
    df = df.drop_duplicates(subset=["content_hash"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    # Save processed dataset
    df.to_csv(PROCESSED_DATASET_PATH, index=False, encoding="utf-8")

    spam_count = int((df["label"] == 1).sum())
    ham_count = int((df["label"] == 0).sum())
    subset_counts = {str(k): int(v) for k, v in df["subset"].value_counts().to_dict().items()}

    stats = {
        "primary_dataset": {
            "name": "SpamAssassin Public Corpus",
            "source_url": SPAMASSASSIN_BASE_URL,
            "attribution": "Apache SpamAssassin Project (Public Corpus, 2002-2005)",
            "raw_files_scanned": raw_file_count,
            "empty_or_invalid_skipped": empty_or_unreadable,
            "records_before_dedup": before_dedup,
            "duplicates_removed": duplicates_removed,
            "missing_values_detected": missing_values_before,
            "total_records": int(len(df)),
            "spam_records": spam_count,
            "legitimate_records": ham_count,
            "spam_ratio": round(spam_count / len(df), 4),
            "legitimate_ratio": round(ham_count / len(df), 4),
            "html_emails_count": int(df["has_html"].sum()),
            "avg_word_count": round(float(df["word_count"].mean()), 2),
            "median_word_count": round(float(df["word_count"].median()), 2),
            "subset_breakdown": subset_counts,
            "limitations": [
                "Emails originate from 2002-2005, so modern phishing lures, crypto scams, and SaaS notifications are underrepresented.",
                "Legitimate emails are skewed toward Apache/technical mailing lists and early-2000s newsletters.",
                "Text-only modeling ignores SPF/DKIM/DMARC authentication, sender IP reputation, and malicious attachment binaries.",
            ],
        }
    }

    with open(DATASET_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return df, stats


def load_enron_validation_dataframe(
    download_if_missing: bool = True,
    force_rebuild: bool = False,
) -> Optional[pd.DataFrame]:
    """Load Enron-Spam preprocessed text files separately as an external validation set.

    Enron-Spam preprocessed files have a different format (plain tokenized Subject + body,
    no raw RFC-2822 headers or MIME HTML structure) from SpamAssassin raw emails.
    Therefore, they are NOT blindly merged into training data and are evaluated separately.
    """
    ensure_directories()
    if not force_rebuild and ENRON_VALIDATION_PATH.exists():
        df = pd.read_csv(ENRON_VALIDATION_PATH, keep_default_na=False)
        if len(df) > 0:
            return df
    if download_if_missing:
        for item in ENRON_ARCHIVES:
            archive_path = ENRON_RAW_DIR / item["filename"]
            if not archive_path.exists() or archive_path.stat().st_size == 0:
                try:
                    download_file(f"{ENRON_BASE_URL}{item['filename']}", archive_path)
                except Exception as exc:
                    logger.warning("Could not download Enron archive %s: %s", item["filename"], exc)

    records: List[Dict] = []
    for item in ENRON_ARCHIVES:
        subset = item["subset"]
        archive_path = ENRON_RAW_DIR / item["filename"]
        if archive_path.exists() and archive_path.stat().st_size > 0:
            try:
                with tarfile.open(archive_path, "r:gz") as tar:
                    for member in tar.getmembers():
                        if not member.isfile() or not member.name.lower().endswith(".txt"):
                            continue
                        parts_lower = [p.lower() for p in Path(member.name).parts]
                        if "spam" in parts_lower:
                            label = 1
                        elif "ham" in parts_lower:
                            label = 0
                        else:
                            continue
                        extracted_f = tar.extractfile(member)
                        if extracted_f is None:
                            continue
                        raw_text = extracted_f.read().decode("latin-1", errors="replace")
                        lines = raw_text.splitlines()
                        subject = ""
                        body = raw_text
                        if lines and lines[0].lower().startswith("subject:"):
                            subject = lines[0][8:].strip()
                            body = "\n".join(lines[1:]).strip()

                        combined = combine_subject_and_body(subject, body)
                        cleaned = clean_email_text(combined, remove_stopwords=False)
                        if not cleaned or len(cleaned) < 3:
                            continue
                        records.append(
                            {
                                "source_dataset": "Enron-Spam (Preprocessed)",
                                "subset": subset,
                                "subject": subject,
                                "body": body,
                                "raw_text": combined,
                                "clean_text": cleaned,
                                "label": label,
                                "label_name": "SPAM" if label == 1 else "NOT SPAM",
                            }
                        )
            except Exception as exc:
                logger.warning("Failed reading Enron archive %s: %s", archive_path.name, exc)
            continue

        subset_dir = ENRON_RAW_DIR / subset
        if not subset_dir.exists():
            continue

        for txt_path in sorted(subset_dir.rglob("*.txt")):
            parts_lower = [p.lower() for p in txt_path.parts]
            if "spam" in parts_lower:
                label = 1
            elif "ham" in parts_lower:
                label = 0
            else:
                continue

            try:
                raw_text = txt_path.read_text(encoding="latin-1", errors="replace")
            except OSError:
                continue

            lines = raw_text.splitlines()
            subject = ""
            body = raw_text
            if lines and lines[0].lower().startswith("subject:"):
                subject = lines[0][8:].strip()
                body = "\n".join(lines[1:]).strip()

            combined = combine_subject_and_body(subject, body)
            cleaned = clean_email_text(combined, remove_stopwords=False)
            if not cleaned or len(cleaned) < 3:
                continue

            records.append(
                {
                    "source_dataset": "Enron-Spam (Preprocessed)",
                    "subset": subset,
                    "subject": subject,
                    "body": body,
                    "raw_text": combined,
                    "clean_text": cleaned,
                    "label": label,
                    "label_name": "SPAM" if label == 1 else "NOT SPAM",
                }
            )

    if not records:
        return None

    enron_df = pd.DataFrame(records).drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    enron_df.to_csv(ENRON_VALIDATION_PATH, index=False, encoding="utf-8")
    return enron_df


def load_processed_dataset() -> pd.DataFrame:
    """Load the processed SpamAssassin dataset from disk."""
    if not PROCESSED_DATASET_PATH.exists():
        df, _ = load_spamassassin_dataframe(download_if_missing=True)
        return df
    return pd.read_csv(PROCESSED_DATASET_PATH, keep_default_na=False)


def load_dataset_stats() -> Dict:
    """Load saved dataset statistics JSON."""
    if DATASET_STATS_PATH.exists():
        with open(DATASET_STATS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}
