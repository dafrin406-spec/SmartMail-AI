"""SmartMail AI — Intelligent Email Spam Detection System (Streamlit Application)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.config import (
    ASSETS_DIR,
    MAX_EML_UPLOAD_BYTES,
    MODEL_FILES,
    PROCESSED_DATASET_PATH,
)
from src.data_loader import load_dataset_stats, load_processed_dataset
from src.predict import (
    _format_feature_label,
    load_evaluation_results,
    load_model_pipeline,
    load_training_metadata,
    predict_email,
    predict_eml_upload,
)
from src.preprocessing import redact_sensitive_preview
from utils.visualization import (
    plot_all_metrics_grouped,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_contributions,
    plot_metric_comparison,
    plot_subset_breakdown,
    plot_top_terms,
)

st.set_page_config(
    page_title="SmartMail AI — Intelligent Email Spam Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "🏠 Home",
    "🔍 Email Analyzer",
    "📊 Model Comparison",
    "🗂️ Dataset Explorer",
    "⚙️ How It Works",
    "📘 About Project",
    "💡 Project Insights",
]

SAMPLE_EMAILS = {
    "Select a sample email...": {"subject": "", "body": ""},
    "Genuine Business Email": {
        "subject": "Q3 Architecture Review & Updated Sprint Schedule",
        "body": (
            "Hi team,\n\n"
            "Following our engineering sync this morning, I have uploaded the updated Q3 "
            "sprint schedule and API migration notes to the internal repository. "
            "Please review section 2 before Thursday's 10:00 AM architecture review and "
            "leave any comments directly on the pull request.\n\n"
            "Best regards,\nPriya Nair\nPlatform Engineering"
        ),
    },
    "Promotional Spam": {
        "subject": "CONGRATULATIONS! Claim Your FREE Cash Bonus Today!!!",
        "body": (
            "ACT NOW! You have been specially selected to receive a FREE $2,500 cash "
            "reward and 100% guaranteed instant credit approval! No credit check required. "
            "Click here immediately to claim your prize before this limited time offer expires: "
            "http://promo-rewards-example.com/claim?id=982341\n"
            "Reply REMOVE to unsubscribe from future promotions."
        ),
    },
    "Urgent Phishing / Account Lure": {
        "subject": "URGENT: Your Account Will Be Suspended Within 24 Hours",
        "body": (
            "Dear Valued Customer,\n\n"
            "We detected unusual sign-in activity on your online banking profile. "
            "To prevent permanent suspension, verify your password, credit card PIN, "
            "and billing details immediately at https://verify-account-alert.example.net/login .\n"
            "Failure to confirm within 24 hours will result in account termination."
        ),
    },
    "HTML Technical Newsletter (Legit)": {
        "subject": "[Apache Dev] Monthly Release Summary & Security Advisories",
        "body": (
            "<html><body><h3>Apache Contributors Digest</h3>"
            "<p>This month's release includes bug fixes for MIME header decoding, "
            "improved unit test coverage across Python 3.12+, and updated documentation "
            "for patch contributors. Read the full changelog on the mailing list archive.</p>"
            "</body></html>"
        ),
    },
    "Short Suspicious Snippet": {
        "subject": "Urgent cash prize",
        "body": "Win $5000 free now click http://example.com",
    },
}


def _load_css() -> None:
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _get_logo_data_uri() -> str:
    logo_path = ASSETS_DIR / "logo.png"
    if logo_path.exists():
        encoded = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    return ""


def _inline_svg_logo(size: int = 58) -> str:
    return f"""
    <svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="smGrad" x1="6" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#22D3EE"/>
          <stop offset="55%" stop-color="#6366F1"/>
          <stop offset="100%" stop-color="#A855F7"/>
        </linearGradient>
      </defs>
      <path d="M32 4L54 13V30C54 44.5 44.6 55.3 32 60C19.4 55.3 10 44.5 10 30V13L32 4Z"
            fill="rgba(10,18,44,0.9)" stroke="url(#smGrad)" stroke-width="3"/>
      <rect x="18" y="22" width="28" height="20" rx="4" stroke="#67E8F9" stroke-width="2.4"/>
      <path d="M19.5 24L32 33.5L44.5 24" stroke="url(#smGrad)" stroke-width="2.4" stroke-linecap="round"/>
      <circle cx="48" cy="18" r="4" fill="#22D3EE"/>
    </svg>
    """


@st.cache_data(show_spinner=False)
def get_cached_artifacts() -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    stats = load_dataset_stats()
    eval_results = load_evaluation_results()
    metadata = load_training_metadata()
    return stats, eval_results, metadata


@st.cache_data(show_spinner=False)
def get_cached_dataset() -> pd.DataFrame:
    if PROCESSED_DATASET_PATH.exists():
        return load_processed_dataset()
    return pd.DataFrame()


@st.cache_resource(show_spinner=False)
def get_cached_pipeline(model_name: str | None = None):
    return load_model_pipeline(model_name)


def _metric_card(label: str, value: str, delta: str = "") -> str:
    delta_html = f'<div class="metric-delta">{delta}</div>' if delta else ""
    return (
        '<div class="glass-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f"{delta_html}"
        "</div>"
    )


def _navigate_to(page_name: str) -> None:
    st.session_state["nav_page"] = page_name


def _require_trained_artifacts(eval_results: Dict[str, Any], stats: Dict[str, Any]) -> bool:
    if eval_results and stats:
        return True
    st.error(
        "Trained model artifacts or dataset statistics were not found. "
        "Please run `python -m src.train_model` in the project directory first."
    )
    return False


def render_home(stats: Dict[str, Any], eval_results: Dict[str, Any], metadata: Dict[str, Any]) -> None:
    logo_uri = _get_logo_data_uri()
    logo_html = (
        f'<img src="{logo_uri}" width="64" height="64" alt="SmartMail AI Logo" style="border-radius:14px;"/>'
        if logo_uri
        else _inline_svg_logo(64)
    )

    st.markdown(
        f"""
        <div class="hero-shell">
          <div class="particle particle-1"></div>
          <div class="particle particle-2"></div>
          <div class="particle particle-3"></div>
          <div style="display:flex; align-items:center; gap:1.3rem; flex-wrap:wrap;">
            <div class="logo-glow-box">{logo_html}</div>
            <div>
              <div class="hero-badge">AI Threat Filtering • Explainable NLP • Local Inference</div>
              <h1 class="hero-title">SmartMail AI — Intelligent Email Spam Detection</h1>
              <p class="hero-subtitle">
                An end-to-end Machine Learning &amp; Natural Language Processing cybersecurity workbench
                trained on the Apache SpamAssassin Public Corpus, benchmarking four supervised classifiers
                with leak-free TF-IDF pipelines and per-message explainability.
              </p>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not _require_trained_artifacts(eval_results, stats):
        return

    ds = stats.get("primary_dataset", {})
    ranked = eval_results.get("ranked_models", [])
    best_name = eval_results.get("best_model_name", "N/A")
    best_row = next((m for m in ranked if m["model_name"] == best_name), ranked[0] if ranked else {})

    total_records = ds.get("total_records", 0)
    spam_records = ds.get("spam_records", 0)
    ham_records = ds.get("legitimate_records", 0)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(
            _metric_card(
                "Total Dataset Emails",
                f"{total_records:,}",
                f"{ds.get('duplicates_removed', 0):,} duplicates removed",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _metric_card(
                "Spam Emails",
                f"{spam_records:,}",
                f"{ds.get('spam_ratio', 0.0) * 100:.1f}% of corpus",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _metric_card(
                "Legitimate Emails",
                f"{ham_records:,}",
                f"{ds.get('legitimate_ratio', 0.0) * 100:.1f}% of corpus",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            _metric_card(
                "Selected Best Model",
                best_name,
                f"Test F1: {best_row.get('f1_score', 0.0) * 100:.2f}%",
            ),
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            _metric_card(
                "Test Accuracy / Prec",
                f"{best_row.get('accuracy', 0.0) * 100:.2f}%",
                f"Precision: {best_row.get('precision', 0.0) * 100:.2f}%",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.1, 1.0])
    with col_left:
        st.plotly_chart(
            plot_metric_comparison(
                ranked, "f1_score", "Benchmark F1-Score Across 4 ML Models", best_name
            ),
            width="stretch",
        )
    with col_right:
        st.plotly_chart(
            plot_class_distribution(
                spam_records, ham_records, "SpamAssassin Corpus Balance (Deduplicated)"
            ),
            width="stretch",
        )

    st.markdown("### Quick Navigation")
    nav_cols = st.columns(3)
    nav_items = [
        ("🔍 Email Analyzer", "Analyze raw emails or .eml files with live feature explanations."),
        ("📊 Model Comparison", "Inspect Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrices."),
        ("🗂️ Dataset Explorer", "Explore the SpamAssassin corpus, subsets, and redacted sample records."),
        ("⚙️ How It Works", "Trace the full leak-free NLP & TF-IDF pipeline step by step."),
        ("📘 About Project", "Read problem statement, architecture, objectives, and limitations."),
        ("💡 Project Insights", "Examine influential spam/legit terms and real test-set errors."),
    ]
    for idx, (page_label, desc) in enumerate(nav_items):
        with nav_cols[idx % 3]:
            st.markdown(
                f'<div class="glass-card" style="min-height:115px; margin-bottom:0.65rem;">'
                f'<div style="font-weight:700; font-size:1.05rem; color:#67e8f9; margin-bottom:0.35rem;">{page_label}</div>'
                f'<div style="color:#cbd5e1; font-size:0.88rem; line-height:1.45;">{desc}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.button(
                f"Open {page_label.split(' ', 1)[1]}",
                key=f"home_nav_{idx}",
                width="stretch",
                on_click=_navigate_to,
                args=(page_label,),
            )


def _render_prediction_output(result: Dict[str, Any]) -> None:
    is_spam = result["prediction"] == 1
    card_cls = "result-card-spam" if is_spam else "result-card-ham"
    pill_cls = "verdict-pill-spam" if is_spam else "verdict-pill-ham"
    verdict_title = "SPAM DETECTED" if is_spam else "NOT SPAM (LEGITIMATE)"
    icon = "🚨" if is_spam else "✅"

    conf_pct = result["confidence"] * 100.0
    spam_prob_str = (
        f"{result['spam_probability'] * 100:.2f}%"
        if result.get("spam_probability") is not None
        else "N/A"
    )
    margin_str = (
        f" | SVM Margin: {result['decision_margin']:+.4f}"
        if result.get("decision_margin") is not None
        else ""
    )

    st.markdown(
        f"""
        <div class="{card_cls}">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.8rem;">
            <div>
              <span class="{pill_cls}">{icon} {verdict_title}</span>
              <h2 style="margin:0.65rem 0 0.2rem 0; color:#F8FAFC;">
                Classification: {result['label']}
              </h2>
              <div style="color:#CBD5E1; font-size:0.92rem;">
                Model Used: <b>{result['model_name']}</b> &nbsp;|&nbsp;
                {result['score_type']}: <b>{conf_pct:.2f}%</b> &nbsp;|&nbsp;
                Spam Score: <b>{spam_prob_str}</b>{margin_str}
              </div>
            </div>
            <div style="text-align:right;">
              <div style="font-size:0.78rem; color:#94A3B8; text-transform:uppercase;">Analyzed Tokens</div>
              <div style="font-size:1.6rem; font-weight:700; color:#F8FAFC;">{result['word_count']}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for warn in result.get("warnings", []):
        st.warning(warn)

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown("#### Explainable ML Feature Breakdown")
    expl = result.get("explanation", {})
    st.caption(f"Explanation Method: {expl.get('method', 'TF-IDF feature weights')}")

    spam_drivers = expl.get("spam_drivers", [])
    legit_drivers = expl.get("legitimate_drivers", [])

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Tokens Pushing Toward SPAM**")
        if spam_drivers:
            chips = "".join(
                f'<span class="token-chip-spam">{d["term"]} ({d["contribution"]:+.3f})</span>'
                for d in spam_drivers
            )
            st.markdown(chips, unsafe_allow_html=True)
        else:
            st.info("No strong spam-indicative tokens matched in this message.")

    with col_b:
        st.markdown("**Tokens Pushing Toward NOT SPAM**")
        if legit_drivers:
            chips = "".join(
                f'<span class="token-chip-ham">{d["term"]} ({d["contribution"]:+.3f})</span>'
                for d in legit_drivers
            )
            st.markdown(chips, unsafe_allow_html=True)
        else:
            st.info("No strong legitimate-indicative tokens matched in this message.")

    if spam_drivers or legit_drivers:
        st.plotly_chart(
            plot_feature_contributions(spam_drivers, legit_drivers),
            width="stretch",
        )

    st.markdown(
        f'<div class="notice-banner"><strong>Important Limitation Notice:</strong> '
        f'{result["limitation_notice"]}</div>',
        unsafe_allow_html=True,
    )


def render_email_analyzer(eval_results: Dict[str, Any]) -> None:
    st.markdown("## 🔍 Live Email Analyzer & Explainability")
    st.caption(
        "Paste email text or safely upload a `.eml` file. All inference runs 100% locally—emails "
        "are never executed, stored, or transmitted to external APIs."
    )

    if not eval_results:
        st.error("Trained models are missing. Run `python -m src.train_model` first.")
        return

    best_name = eval_results.get("best_model_name", "Logistic Regression")
    model_options = [best_name] + [m for m in MODEL_FILES.keys() if m != best_name]

    if "analyzer_subject" not in st.session_state:
        st.session_state["analyzer_subject"] = ""
    if "analyzer_body" not in st.session_state:
        st.session_state["analyzer_body"] = ""

    def _apply_sample():
        choice = st.session_state.get("sample_selector", "Select a sample email...")
        if choice in SAMPLE_EMAILS and choice != "Select a sample email...":
            st.session_state["analyzer_subject"] = SAMPLE_EMAILS[choice]["subject"]
            st.session_state["analyzer_body"] = SAMPLE_EMAILS[choice]["body"]

    def _clear_inputs():
        st.session_state["analyzer_subject"] = ""
        st.session_state["analyzer_body"] = ""
        st.session_state["sample_selector"] = "Select a sample email..."
        st.session_state.pop("last_prediction", None)

    tab_text, tab_eml = st.tabs(["✉️ Paste Email Content", "📎 Upload .eml File"])

    with tab_text:
        st.markdown('<div class="scanner-box"><div class="scanner-beam"></div>', unsafe_allow_html=True)
        c_model, c_sample = st.columns([1, 1.2])
        with c_model:
            selected_model = st.selectbox(
                "Classifier Model",
                options=model_options,
                index=0,
                help="Defaults to the highest-ranked model from evaluation.",
            )
        with c_sample:
            st.selectbox(
                "Load Sample Test Message",
                options=list(SAMPLE_EMAILS.keys()),
                key="sample_selector",
                on_change=_apply_sample,
            )

        subject_val = st.text_input(
            "Email Subject",
            key="analyzer_subject",
            placeholder="e.g., Q3 Architecture Review or Urgent Account Verification...",
        )
        body_val = st.text_area(
            "Email Body (Plain Text or HTML)",
            key="analyzer_body",
            height=210,
            placeholder="Paste the email message body here...",
        )

        btn_col1, btn_col2, _ = st.columns([1.2, 0.8, 3])
        with btn_col1:
            analyze_clicked = st.button("⚡ Analyze Email", type="primary", width="stretch")
        with btn_col2:
            st.button("🧹 Clear", on_click=_clear_inputs, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        if analyze_clicked:
            with st.spinner("Running preprocessing, TF-IDF vectorization, and local inference..."):
                try:
                    pipeline = get_cached_pipeline(selected_model)
                    prediction = predict_email(
                        subject=subject_val,
                        body=body_val,
                        model_name=selected_model,
                        pipeline=pipeline,
                    )
                    st.session_state["last_prediction"] = prediction
                except ValueError as err:
                    st.warning(str(err))
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

        if "last_prediction" in st.session_state:
            _render_prediction_output(st.session_state["last_prediction"])

    with tab_eml:
        eml_model = st.selectbox(
            "Classifier Model for .eml Scan",
            options=model_options,
            index=0,
            key="eml_model_select",
        )
        uploaded = st.file_uploader(
            f"Upload an individual .eml file (Max {MAX_EML_UPLOAD_BYTES // (1024 * 1024)} MB)",
            type=["eml"],
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            if st.button("🛡️ Scan Uploaded .eml", type="primary"):
                with st.spinner("Safely parsing RFC-2822 headers & MIME body..."):
                    try:
                        pipeline = get_cached_pipeline(eml_model)
                        parsed, eml_result = predict_eml_upload(
                            raw_bytes, model_name=eml_model, pipeline=pipeline
                        )
                        with st.expander("Parsed Email Preview (Scripts Stripped)", expanded=False):
                            st.write("**Subject:**", parsed.get("subject") or "(No Subject)")
                            st.write("**MIME Content-Type:**", parsed.get("content_type"))
                            st.text_area(
                                "Extracted Body Preview",
                                value=redact_sensitive_preview(parsed.get("body", ""), max_len=1500),
                                height=160,
                                disabled=True,
                            )
                        _render_prediction_output(eml_result)
                    except ValueError as err:
                        st.warning(str(err))
                    except Exception as exc:
                        st.error(f"Could not process .eml file safely: {exc}")


def render_model_comparison(eval_results: Dict[str, Any]) -> None:
    st.markdown("## 📊 Model Comparison & Evaluation")
    if not eval_results:
        st.error("Evaluation results missing. Run `python -m src.train_model` first.")
        return

    ranked = eval_results.get("ranked_models", [])
    best_name = eval_results.get("best_model_name", "")
    justification = eval_results.get("selection_justification", "")

    st.markdown(
        f"""
        <div class="glass-card" style="border-color: rgba(34,211,238,0.55); margin-bottom:1.2rem;">
          <div class="metric-label">Selected Production Model</div>
          <div class="metric-value" style="color:#67E8F9;">🏆 {best_name}</div>
          <p style="color:#E2E8F0; margin-top:0.6rem; margin-bottom:0; line-height:1.55;">
            {justification}
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Metrics explanation in plain language
    with st.expander("📖 Understanding Evaluation Metrics & Why False Positives Matter", expanded=False):
        st.markdown(
            """
            - **Accuracy**: Overall percentage of emails classified correctly. Can be misleading if one class dominates.
            - **Precision**: Out of all emails predicted as **SPAM**, how many were truly spam. High precision means very few legitimate emails are wrongly flagged.
            - **Recall**: Out of all actual **SPAM** emails, how many did the model catch.
            - **F1-Score**: Harmonic mean of Precision and Recall, balancing missed spam against false alarms.
            - **ROC-AUC**: Ranking quality across all classification thresholds (1.00 = perfect separation).
            - **False Positive (FP)** *(Critical)*: A genuine email wrongly marked as **SPAM**. Users could miss important work, financial, or personal mail.
            - **False Negative (FN)**: A spam email that slips through as **NOT SPAM**.
            """
        )

    # Comparison Table
    table_rows = []
    for m in ranked:
        cm = m["confusion_matrix"]
        table_rows.append(
            {
                "Model": m["model_name"],
                "Accuracy": f"{m['accuracy'] * 100:.2f}%",
                "Precision": f"{m['precision'] * 100:.2f}%",
                "Recall": f"{m['recall'] * 100:.2f}%",
                "F1-Score": f"{m['f1_score'] * 100:.2f}%",
                "ROC-AUC": f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A",
                "CV F1": f"{m['cv_mean_f1'] * 100:.2f}% ± {m['cv_std_f1'] * 100:.2f}% ({m.get('cv_folds', 5)}-fold)",
                "False Positives (FP)": cm["fp"],
                "False Negatives (FN)": cm["fn"],
                "Selection Score": f"{m.get('selection_score', 0.0):.4f}",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.plotly_chart(plot_all_metrics_grouped(ranked), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_metric_comparison(ranked, "accuracy", "Accuracy Comparison", best_name),
            width="stretch",
        )
        st.plotly_chart(
            plot_metric_comparison(ranked, "recall", "Recall Comparison", best_name),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            plot_metric_comparison(ranked, "precision", "Precision Comparison (Low False Alarms)", best_name),
            width="stretch",
        )
        st.plotly_chart(
            plot_metric_comparison(ranked, "f1_score", "F1-Score Comparison", best_name),
            width="stretch",
        )

    st.markdown("### Confusion Matrices (Held-Out Stratified Test Set)")
    cm_cols = st.columns(2)
    for idx, m in enumerate(ranked):
        with cm_cols[idx % 2]:
            st.plotly_chart(
                plot_confusion_matrix(m["confusion_matrix"], m["model_name"]),
                width="stretch",
            )

    # External Enron-Spam validation if available
    enron = eval_results.get("external_enron_validation", {})
    if enron.get("available") and enron.get("results"):
        st.markdown("### 🌐 External Cross-Domain Validation (Enron-Spam Corpus)")
        st.info(enron.get("note", ""))
        enron_rows = [
            {
                "Model (Trained on SpamAssassin)": r["model_name"],
                "Enron Emails Tested": enron.get("record_count", 0),
                "Accuracy": f"{r['accuracy'] * 100:.2f}%",
                "Precision": f"{r['precision'] * 100:.2f}%",
                "Recall": f"{r['recall'] * 100:.2f}%",
                "F1-Score": f"{r['f1_score'] * 100:.2f}%",
                "FP": r["confusion_matrix"]["fp"],
                "FN": r["confusion_matrix"]["fn"],
            }
            for r in enron["results"]
        ]
        st.dataframe(pd.DataFrame(enron_rows), width="stretch", hide_index=True)


def render_dataset_explorer(stats: Dict[str, Any]) -> None:
    st.markdown("## 🗂️ Dataset Explorer")
    if not stats:
        st.error("Dataset statistics not found. Run `python -m src.train_model` first.")
        return

    ds = stats.get("primary_dataset", {})
    st.markdown(
        f"""
        <div class="glass-card" style="margin-bottom:1.1rem;">
          <div class="metric-label">Primary Corpus Attribution</div>
          <div style="font-size:1.15rem; font-weight:700; color:#F8FAFC;">{ds.get('name', 'SpamAssassin Public Corpus')}</div>
          <div style="color:#CBD5E1; margin-top:0.35rem;">
            Source: <a href="{ds.get('source_url', '#')}" target="_blank" style="color:#22D3EE;">{ds.get('source_url', '')}</a>
            &nbsp;|&nbsp; Attribution: {ds.get('attribution', '')}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_metric_card("Raw Files Scanned", f"{ds.get('raw_files_scanned', 0):,}"), unsafe_allow_html=True)
    with c2:
        st.markdown(_metric_card("Deduplicated Records", f"{ds.get('total_records', 0):,}"), unsafe_allow_html=True)
    with c3:
        st.markdown(_metric_card("Duplicates Removed", f"{ds.get('duplicates_removed', 0):,}"), unsafe_allow_html=True)
    with c4:
        st.markdown(
            _metric_card(
                "HTML Emails Parsed",
                f"{ds.get('html_emails_count', 0):,}",
                f"Avg words: {ds.get('avg_word_count', 0):.1f}",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            plot_class_distribution(ds.get("spam_records", 0), ds.get("legitimate_records", 0)),
            width="stretch",
        )
    with g2:
        st.plotly_chart(
            plot_subset_breakdown(ds.get("subset_breakdown", {})),
            width="stretch",
        )

    st.markdown("### Preprocessing & Quality Summary")
    st.markdown(
        """
        1. **RFC-2822 & MIME Parsing**: Extracts decoded MIME headers (`Subject`) and walks multipart trees safely without executing scripts or binary attachments.
        2. **HTML Sanitization**: Strips `<script>`, `<style>`, and HTML tags via BeautifulSoup while unescaping entities.
        3. **Semantic Normalization**: Maps URLs (`url_token`), email addresses (`email_token`), currency signs (`currency_token`), and long numeric sequences (`num_token`) so structural spam cues are preserved.
        4. **Deduplication & Validation**: Computes SHA-256 hashes of normalized emails to eliminate duplicate messages and skips empty/non-email `cmds` index files.
        """
    )

    st.markdown("### Sample Processed Records (Privacy-Redacted)")
    df = get_cached_dataset()
    if not df.empty:
        f1, f2, f3 = st.columns([1, 1, 1.6])
        with f1:
            cls_filter = st.selectbox("Filter by Class", ["All", "SPAM", "NOT SPAM"])
        with f2:
            subsets = ["All"] + sorted(df["subset"].unique().tolist())
            sub_filter = st.selectbox("Filter by Subset", subsets)
        with f3:
            keyword = st.text_input("Search Subject / Text", placeholder="e.g., apache, offer, account...")

        filtered = df.copy()
        if cls_filter != "All":
            filtered = filtered[filtered["label_name"] == cls_filter]
        if sub_filter != "All":
            filtered = filtered[filtered["subset"] == sub_filter]
        if keyword.strip():
            kw = keyword.strip().lower()
            filtered = filtered[
                filtered["subject"].str.lower().str.contains(kw, na=False)
                | filtered["clean_text"].str.lower().str.contains(kw, na=False)
            ]

        st.caption(f"Showing up to 15 of {len(filtered):,} matching records (addresses & numbers redacted).")
        preview_rows = []
        for _, row in filtered.head(15).iterrows():
            preview_rows.append(
                {
                    "Label": row["label_name"],
                    "Subset": row["subset"],
                    "Words": int(row["word_count"]),
                    "HTML?": bool(row["has_html"]),
                    "Subject (Redacted)": redact_sensitive_preview(str(row["subject"]), 80) or "(No Subject)",
                    "Body Snippet (Redacted)": redact_sensitive_preview(str(row["body"]), 180),
                }
            )
        st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)

    st.markdown("### Dataset Limitations")
    for lim in ds.get("limitations", []):
        st.warning(lim)


def render_how_it_works() -> None:
    st.markdown("## ⚙️ How SmartMail AI Works")
    st.caption("End-to-end leak-free Machine Learning & NLP architecture from raw email bytes to explainable prediction.")

    steps = [
        ("1", "Email Dataset", "Ingests genuine raw RFC-2822 emails from the Apache SpamAssassin Public Corpus across 5 subsets (easy_ham, easy_ham_2, hard_ham, spam, spam_2)."),
        ("2", "Email Parsing & Cleaning", "Decodes MIME headers, strips HTML tags/scripts safely, maps URLs/currency/numbers to semantic tokens, and removes exact duplicates."),
        ("3", "Stratified Split (Anti-Leakage)", "Splits data 80/20 with stratification and fixed random seed (42) BEFORE any vectorizer fitting so test vocabulary never leaks into training."),
        ("4", "TF-IDF Vectorization", "Converts cleaned text into weighted word unigrams/bigrams (and character 3–5 n-grams for linear models) using sublinear term frequency."),
        ("5", "Model Training & Tuning", "Trains Multinomial Naive Bayes, Logistic Regression, Random Forest, and LinearSVC with class balancing and training-only Stratified K-Fold GridSearchCV."),
        ("6", "Evaluation & Selection", "Compares Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrices; selects the best model prioritizing F1 and low False Positives."),
        ("7", "Live Prediction & XAI", "Applies the identical preprocessing pipeline to new text or .eml uploads and visualizes exact model feature contributions."),
    ]

    cols = st.columns(4)
    for idx, (num, title, body) in enumerate(steps[:4]):
        with cols[idx]:
            st.markdown(
                f'<div class="pipeline-step"><div class="step-num">{num}</div>'
                f'<div style="font-weight:700; color:#F8FAFC; margin-bottom:0.35rem;">{title}</div>'
                f'<div style="color:#CBD5E1; font-size:0.86rem; line-height:1.45;">{body}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br/>", unsafe_allow_html=True)
    cols2 = st.columns(3)
    for idx, (num, title, body) in enumerate(steps[4:]):
        with cols2[idx]:
            st.markdown(
                f'<div class="pipeline-step"><div class="step-num">{num}</div>'
                f'<div style="font-weight:700; color:#F8FAFC; margin-bottom:0.35rem;">{title}</div>'
                f'<div style="color:#CBD5E1; font-size:0.86rem; line-height:1.45;">{body}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown("### Why TF-IDF + Supervised Classifiers?")
    st.info(
        "TF-IDF (Term Frequency – Inverse Document Frequency) down-weights ubiquitous filler words "
        "while amplifying terms that distinguish specific email classes. Combined with regularized linear "
        "or probabilistic models (Logistic Regression, LinearSVC, Naive Bayes), high-dimensional sparse "
        "text representations train in seconds locally without requiring cloud GPUs or paid APIs."
    )


def render_about_project(stats: Dict[str, Any], eval_results: Dict[str, Any]) -> None:
    st.markdown("## 📘 About SmartMail AI")
    ds = stats.get("primary_dataset", {})
    best_name = eval_results.get("best_model_name", "Selected Model")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="glass-card" style="height:100%;">
              <h3>Problem Statement</h3>
              <p style="color:#CBD5E1; line-height:1.6;">
                Email users receive large volumes of unsolicited promotional, deceptive, and phishing messages.
                Manual triage wastes productive time and increases the risk of overlooking legitimate messages
                or clicking malicious lures.
              </p>
              <h3>Objectives</h3>
              <ul style="color:#CBD5E1; line-height:1.6;">
                <li>Build a genuine local ML + NLP pipeline trained on public email corpora.</li>
                <li>Compare four distinct supervised classifiers fairly on stratified splits.</li>
                <li>Minimize False Positives so legitimate communication is protected.</li>
                <li>Deliver transparent, human-understandable prediction explanations.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="glass-card" style="height:100%;">
              <h3>Existing vs. Proposed System</h3>
              <p style="color:#CBD5E1; line-height:1.6;">
                <b>Existing Limitations:</b> Static keyword blacklists fail against obfuscated text and
                generate frequent false alarms, while many demo apps rely on SMS datasets or opaque cloud APIs.
              </p>
              <p style="color:#CBD5E1; line-height:1.6;">
                <b>Proposed System:</b> SmartMail AI parses real RFC-2822 emails ({ds.get('total_records', 0):,} deduplicated messages),
                benchmarks four Scikit-learn models, deploys <b>{best_name}</b> locally via Joblib, and
                provides real-time feature attribution in an interactive Streamlit dashboard.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="glass-card">
          <h3>Technology Stack, Applications &amp; Scope Limitations</h3>
          <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap:1rem; color:#CBD5E1;">
            <div>
              <strong style="color:#67E8F9;">Core Technologies</strong>
              <ul>
                <li>Python, Scikit-learn, Pandas, NumPy</li>
                <li>BeautifulSoup4, lxml, NLTK, Joblib</li>
                <li>Streamlit, Plotly, Custom CSS, Pytest</li>
              </ul>
            </div>
            <div>
              <strong style="color:#67E8F9;">Practical Applications</strong>
              <ul>
                <li>Personal &amp; academic email triage assistant</li>
                <li>Security awareness &amp; NLP education tool</li>
                <li>Pre-filtering layer in mail ingestion workflows</li>
              </ul>
            </div>
            <div>
              <strong style="color:#FDE68A;">Known Limitations</strong>
              <ul>
                <li>Prototype classifier, not a full enterprise mail gateway</li>
                <li>Does not inspect SPF/DKIM/DMARC, DNS, or binary payloads</li>
                <li>Corpus reflects 2002–2005 SpamAssassin era distributions</li>
              </ul>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_project_insights(eval_results: Dict[str, Any], stats: Dict[str, Any]) -> None:
    st.markdown("## 💡 Project Insights & Error Analysis")
    if not eval_results:
        st.error("Evaluation results missing. Run `python -m src.train_model` first.")
        return

    insights = eval_results.get("global_insights", {})
    terms_block = insights.get("linear_reference_terms") or insights.get("best_model_terms", {})
    spam_terms = [
        {"term": _format_feature_label(t["term"]), "weight": t["weight"]}
        for t in terms_block.get("top_spam_terms", [])
    ]
    ham_terms = [
        {"term": _format_feature_label(t["term"]), "weight": t["weight"]}
        for t in terms_block.get("top_legitimate_terms", [])
    ]

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_top_terms(spam_terms, "Most Influential Spam-Indicative Terms", "#EF4444"),
            width="stretch",
        )
        st.caption(
            "Positive weights learned from training emails highlight patterns common in spam "
            "(promotional triggers, URLs, currency tokens, urgency cues)."
        )
    with c2:
        st.plotly_chart(
            plot_top_terms(ham_terms, "Most Influential Legitimate-Email Terms", "#10B981"),
            width="stretch",
        )
        st.caption(
            "Negative weights reflect vocabulary strongly associated with legitimate technical, "
            "mailing-list, and conversational correspondence."
        )

    st.markdown("### Real Classification Errors Observed on Held-Out Test Set")
    st.caption(
        "Examining actual False Positives and False Negatives reveals why text-only classifiers "
        "must balance precision and recall carefully."
    )
    errors = insights.get("error_examples", {})
    fp_list = errors.get("false_positives", [])
    fn_list = errors.get("false_negatives", [])

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("#### ⚠️ Sample False Positives (Legitimate → Flagged as SPAM)")
        if fp_list:
            for item in fp_list:
                with st.expander(f"[{item['subset']}] {item['subject']}"):
                    st.write(item["preview"])
        else:
            st.success("Zero false positives observed on the held-out test set!")

    with e2:
        st.markdown("#### 🕳️ Sample False Negatives (Spam → Missed as NOT SPAM)")
        if fn_list:
            for item in fn_list:
                with st.expander(f"[{item['subset']}] {item['subject']}"):
                    st.write(item["preview"])
        else:
            st.success("Zero false negatives observed on the held-out test set!")

    st.markdown("### Key Takeaways")
    st.info(
        "• `hard_ham` emails (commercial HTML newsletters and announcements) closely resemble spam "
        "formatting, which is why HTML stripping and character/word n-grams significantly impact precision.\n\n"
        "• Linear models (`LinearSVC` and `Logistic Regression`) combined with word + character TF-IDF "
        "consistently outperform shallow trees on high-dimensional sparse text."
    )


def main() -> None:
    _load_css()
    stats, eval_results, metadata = get_cached_artifacts()

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = PAGES[0]

    with st.sidebar:
        logo_uri = _get_logo_data_uri()
        if logo_uri:
            st.image(logo_uri, width=56)
        st.markdown("### SmartMail AI")
        st.caption("Cybersecurity ML & NLP System")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()
        if eval_results:
            best_name = eval_results.get("best_model_name", "N/A")
            ranked = eval_results.get("ranked_models", [])
            best_row = next((m for m in ranked if m["model_name"] == best_name), {})
            st.markdown(
                f"""
                <div style="font-size:0.82rem; color:#CBD5E1; line-height:1.55;">
                  <div style="color:#67E8F9; font-weight:700; margin-bottom:0.25rem;">ACTIVE MODEL</div>
                  <div><b>{best_name}</b></div>
                  <div>Test F1: <b>{best_row.get('f1_score', 0.0)*100:.2f}%</b></div>
                  <div>Precision: <b>{best_row.get('precision', 0.0)*100:.2f}%</b></div>
                  <div>Train Split: <b>{metadata.get('train_records', 0):,}</b> | Test: <b>{metadata.get('test_records', 0):,}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if selected_page == PAGES[0]:
        render_home(stats, eval_results, metadata)
    elif selected_page == PAGES[1]:
        render_email_analyzer(eval_results)
    elif selected_page == PAGES[2]:
        render_model_comparison(eval_results)
    elif selected_page == PAGES[3]:
        render_dataset_explorer(stats)
    elif selected_page == PAGES[4]:
        render_how_it_works()
    elif selected_page == PAGES[5]:
        render_about_project(stats, eval_results)
    elif selected_page == PAGES[6]:
        render_project_insights(eval_results, stats)


if __name__ == "__main__":
    main()
