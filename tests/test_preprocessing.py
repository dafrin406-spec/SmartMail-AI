"""Unit tests for email parsing and text preprocessing."""

from __future__ import annotations

import pytest

from src.email_parser import html_to_text, parse_eml_file_bytes, parse_raw_email
from src.preprocessing import (
    clean_email_text,
    combine_subject_and_body,
    redact_sensitive_preview,
    strip_html_markup,
)


def test_html_to_text_removes_scripts_and_tags():
    raw_html = (
        "<html><head><script>alert('xss')</script><style>body{color:red;}</style></head>"
        "<body><h1>Hello Team</h1><p>Meeting at <b>10:00 AM</b>.</p></body></html>"
    )
    extracted = html_to_text(raw_html)
    assert "alert" not in extracted
    assert "color:red" not in extracted
    assert "Hello Team" in extracted
    assert "Meeting at 10:00 AM" in extracted


def test_parse_raw_email_multipart_with_html_and_plain():
    raw_eml = (
        b"From: sender@example.com\r\n"
        b"To: team@example.com\r\n"
        b"Subject: =?UTF-8?B?UHJvamVjdCBVcGRhdGU=?=\r\n"
        b"MIME-Version: 1.0\r\n"
        b"Content-Type: multipart/alternative; boundary=\"BOUND123\"\r\n\r\n"
        b"--BOUND123\r\n"
        b"Content-Type: text/plain; charset=\"utf-8\"\r\n\r\n"
        b"Please review the attached sprint schedule before Friday.\r\n"
        b"--BOUND123\r\n"
        b"Content-Type: text/html; charset=\"utf-8\"\r\n\r\n"
        b"<html><body><p>Please review the attached sprint schedule before Friday.</p></body></html>\r\n"
        b"--BOUND123--\r\n"
    )
    parsed = parse_raw_email(raw_eml)
    assert parsed["subject"] == "Project Update"
    assert "sprint schedule" in parsed["body"].lower()
    assert parsed["has_html"] == "true"


def test_parse_eml_file_bytes_enforces_size_and_empty_checks():
    with pytest.raises(ValueError):
        parse_eml_file_bytes(b"   ")

    with pytest.raises(ValueError):
        parse_eml_file_bytes(b"x" * (2 * 1024 * 1024 + 10))


def test_clean_email_text_normalizes_semantic_tokens():
    raw = "URGENT!! Visit https://promo.example.com or email win@promo.com for $5000!!!"
    cleaned = clean_email_text(raw)
    assert "url_token" in cleaned
    assert "email_token" in cleaned
    assert "currency_token" in cleaned
    assert "num_token" in cleaned
    assert "exclaim_token" in cleaned


def test_clean_email_text_handles_empty_and_unusual_characters():
    assert clean_email_text("") == ""
    unusual = "Hello \x00\x01 🚀✨ café résumé — check report!"
    cleaned = clean_email_text(unusual)
    assert "hello" in cleaned
    assert "report" in cleaned


def test_combine_subject_and_body_and_redaction():
    combined = combine_subject_and_body("Weekly Sync", "Contact alice@company.org or 9876543210")
    assert combined.startswith("Subject: Weekly Sync")
    redacted = redact_sensitive_preview(combined)
    assert "alice@company.org" not in redacted
    assert "9876543210" not in redacted
    assert "[redacted-email]" in redacted
