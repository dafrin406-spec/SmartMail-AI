"""Safe RFC-2822 email and HTML content parser for SmartMail AI."""

from __future__ import annotations

import email
from email import policy
from email.header import decode_header
from email.message import Message
import html
import re
from typing import Dict, Optional

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
import warnings

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

_FALLBACK_CHARSETS = ("utf-8", "latin-1", "cp1252", "ascii")
_MAX_HTML_BYTES_FOR_SOUP = 500_000


def _decode_bytes(payload: bytes, declared_charset: Optional[str] = None) -> str:
    """Decode raw email bytes using declared charset with safe fallbacks."""
    if not payload:
        return ""
    charsets = []
    if declared_charset:
        charsets.append(declared_charset.strip().strip('"').lower())
    for cs in _FALLBACK_CHARSETS:
        if cs not in charsets:
            charsets.append(cs)

    for charset in charsets:
        try:
            return payload.decode(charset, errors="strict")
        except (LookupError, UnicodeDecodeError):
            continue
    return payload.decode("utf-8", errors="replace")


def decode_mime_header(raw_header: Optional[str]) -> str:
    """Decode RFC-2047 MIME-encoded header text safely."""
    if not raw_header:
        return ""
    try:
        parts = decode_header(str(raw_header))
    except Exception:
        return str(raw_header)

    decoded_chunks = []
    for chunk, charset in parts:
        if isinstance(chunk, bytes):
            decoded_chunks.append(_decode_bytes(chunk, charset))
        else:
            decoded_chunks.append(str(chunk))
    return " ".join(part.strip() for part in decoded_chunks if part).strip()


def html_to_text(html_content: str) -> str:
    """Convert HTML email markup into readable plain text without executing scripts."""
    if not html_content:
        return ""
    # Guard against excessively large HTML payloads causing parser slowdowns
    snippet = html_content[:_MAX_HTML_BYTES_FOR_SOUP]
    try:
        soup = BeautifulSoup(snippet, "lxml")
    except Exception:
        soup = BeautifulSoup(snippet, "html.parser")

    for tag in soup(["script", "style", "noscript", "head", "meta", "link"]):
        tag.decompose()

    text = soup.get_text(separator=" ")
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_part_text(part: Message) -> tuple[str, str]:
    """Return (plain_text, html_text) extracted from a single non-multipart MIME part."""
    content_type = (part.get_content_type() or "text/plain").lower()
    disposition = (part.get("Content-Disposition") or "").lower()
    if "attachment" in disposition and content_type not in ("text/plain", "text/html"):
        return "", ""

    if content_type not in ("text/plain", "text/html") and not content_type.startswith("text/"):
        return "", ""

    try:
        payload = part.get_payload(decode=True)
    except Exception:
        payload = None

    if payload is None:
        raw_payload = part.get_payload()
        text = raw_payload if isinstance(raw_payload, str) else ""
    elif isinstance(payload, bytes):
        text = _decode_bytes(payload, part.get_content_charset())
    else:
        text = str(payload)

    if content_type == "text/html":
        return "", html_to_text(text)
    if "<html" in text[:400].lower() or "</p>" in text.lower() or "<br" in text.lower():
        # Some spam messages send HTML inside text/plain parts
        return html_to_text(text), ""
    return text, ""


def parse_raw_email(raw_bytes: bytes) -> Dict[str, str]:
    """Parse raw RFC-2822 email bytes into subject, body, and metadata safely.

    Never executes attachments, external links, or scripts.
    """
    if not raw_bytes:
        return {"subject": "", "body": "", "content_type": "empty", "has_html": "false"}

    msg: Optional[Message] = None
    for parse_policy in (policy.default, policy.compat32):
        try:
            msg = email.message_from_bytes(raw_bytes, policy=parse_policy)
            break
        except Exception:
            continue

    if msg is None:
        fallback_text = _decode_bytes(raw_bytes)
        return {
            "subject": "",
            "body": fallback_text.strip(),
            "content_type": "raw_fallback",
            "has_html": "false",
        }

    subject = decode_mime_header(msg.get("Subject", ""))
    plain_segments = []
    html_segments = []

    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                continue
            plain_t, html_t = _extract_part_text(part)
            if plain_t:
                plain_segments.append(plain_t)
            if html_t:
                html_segments.append(html_t)
    else:
        plain_t, html_t = _extract_part_text(msg)
        if plain_t:
            plain_segments.append(plain_t)
        if html_t:
            html_segments.append(html_t)

    plain_combined = "\n".join(seg.strip() for seg in plain_segments if seg.strip())
    html_combined = "\n".join(seg.strip() for seg in html_segments if seg.strip())

    # Prefer plain text when substantial; otherwise use extracted HTML text.
    # If both exist and differ significantly (e.g., multipart spam hiding links in HTML),
    # append HTML text when plain text is very short.
    if plain_combined and len(plain_combined) >= 40:
        body = plain_combined
    elif html_combined and plain_combined:
        body = f"{plain_combined}\n{html_combined}".strip()
    else:
        body = plain_combined or html_combined

    if not body and not subject:
        # Last-resort fallback for completely non-standard raw text
        body = _decode_bytes(raw_bytes)

    return {
        "subject": subject.strip(),
        "body": body.strip(),
        "content_type": str(msg.get_content_type() or "unknown"),
        "has_html": "true" if bool(html_segments) else "false",
    }


def parse_eml_file_bytes(file_bytes: bytes, max_bytes: int = 2 * 1024 * 1024) -> Dict[str, str]:
    """Validate size and parse an uploaded .eml file safely."""
    if len(file_bytes) > max_bytes:
        raise ValueError(
            f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )
    if not file_bytes.strip():
        raise ValueError("Uploaded .eml file is empty.")
    return parse_raw_email(file_bytes)
