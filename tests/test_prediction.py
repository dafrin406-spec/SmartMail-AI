"""End-to-end prediction and explainability tests across diverse email scenarios."""

from __future__ import annotations

import pytest

from src.config import BEST_MODEL_FILE, MODELS_DIR
from src.predict import load_model_pipeline, predict_email, predict_eml_upload


def _skip_if_untrained():
    if not (MODELS_DIR / BEST_MODEL_FILE).exists():
        pytest.skip("Trained model artifacts not yet generated.")


def test_predict_genuine_business_email():
    _skip_if_untrained()
    pipe = load_model_pipeline()
    res = predict_email(
        subject="Updated Python Documentation and Release Notes",
        body=(
            "Hi colleagues, I merged the documentation updates for the parser module "
            "and pushed the unit tests to the main branch. Let me know if you spot any issues "
            "before Thursday's engineering meeting."
        ),
        pipeline=pipe,
    )
    assert res["label"] == "NOT SPAM"
    assert res["prediction"] == 0
    assert 0.0 <= res["confidence"] <= 1.0
    assert "explanation" in res


def test_predict_promotional_and_phishing_spam():
    _skip_if_untrained()
    pipe = load_model_pipeline()
    promo = predict_email(
        subject="FREE Cash Bonus $5000 Guaranteed Offer!!!",
        body=(
            "Act now! Click here http://promo.example.com to claim your free money "
            "guaranteed instant approval lowest mortgage rate unsubscribe remove."
        ),
        pipeline=pipe,
    )
    assert promo["label"] == "SPAM"
    assert promo["prediction"] == 1
    assert len(promo["explanation"]["spam_drivers"]) > 0


def test_predict_empty_input_raises_value_error():
    _skip_if_untrained()
    pipe = load_model_pipeline()
    with pytest.raises(ValueError):
        predict_email(subject="   ", body="\n\t ", pipeline=pipe)


def test_predict_short_message_emits_warning():
    _skip_if_untrained()
    pipe = load_model_pipeline()
    res = predict_email(subject="Hello", body="Free money", pipeline=pipe)
    assert res["label"] in ("SPAM", "NOT SPAM")
    assert any("short" in w.lower() for w in res["warnings"])


def test_predict_html_long_and_unusual_characters():
    _skip_if_untrained()
    pipe = load_model_pipeline()
    html_body = (
        "<html><body><h1>Quarterly Engineering Summary</h1>"
        + ("<p>All integration tests passed cleanly across local environments.</p>" * 40)
        + "<p>Unicode note: café résumé naïve 🚀</p></body></html>"
    )
    res = predict_email(subject="Quarterly Summary", body=html_body, pipeline=pipe)
    assert res["label"] in ("SPAM", "NOT SPAM")
    assert res["word_count"] > 50


def test_predict_uploaded_eml_bytes():
    _skip_if_untrained()
    pipe = load_model_pipeline()
    eml_bytes = (
        b"From: offers@promo-example.com\r\n"
        b"Subject: Urgent Limited Offer - Win Cash Now\r\n"
        b"Content-Type: text/plain; charset=utf-8\r\n\r\n"
        b"Click http://example.com/offer to claim your $1000 bonus today! Remove to opt out.\r\n"
    )
    parsed, res = predict_eml_upload(eml_bytes, pipeline=pipe)
    assert parsed["subject"] == "Urgent Limited Offer - Win Cash Now"
    assert res["label"] == "SPAM"
