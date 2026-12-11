# SmartMail AI — Intelligent Email Spam Detection System

An end-to-end Machine Learning and Natural Language Processing web application built in Python, Scikit-learn, Plotly, and Streamlit to classify emails into **SPAM** or **NOT SPAM (LEGITIMATE)** with transparent, per-message feature explanations.

---

## Abstract

Unsolicited spam and phishing emails waste user time, clutter inboxes, and expose individuals and organizations to credential theft and fraud. **SmartMail AI** implements a complete, leak-free supervised text-classification pipeline trained on the **Apache SpamAssassin Public Corpus** (`5,867` deduplicated raw RFC-2822 emails) and externally cross-validated on `15,776` preprocessed messages from the **Enron-Spam Corpus**. Four classical machine learning algorithms—**Multinomial Naive Bayes**, **Logistic Regression**, **Random Forest**, and **Support Vector Machine (LinearSVC)**—are benchmarked under an identical stratified 80/20 split and 5-fold stratified cross-validation. Based on domain-weighted evaluation prioritizing Precision and F1-score to minimize false positives on legitimate mail, **LinearSVC** (`C=1.0`, word + character TF-IDF) was selected as the production classifier (`99.06%` accuracy, `98.30%` precision, `98.58%` recall, `98.44%` F1-score, `0.9994` ROC-AUC, and only `6` false positives out of `822` legitimate test emails). All inference and feature-level explanations run 100% locally without paid APIs or external cloud services.

---

## 1. Introduction & Problem Statement

Email remains the primary communication medium across academia, enterprise, and personal workflows, making it a persistent target for promotional spam, scams, and phishing lures. Manually triaging unwanted messages is slow and error-prone, while naive rule-based filters struggle against obfuscated phrasing or accidentally quarantine genuine correspondence.

**Problem Statement:** Design and build a reproducible, locally executable Machine Learning + NLP application that parses real email formats (including subjects, MIME multipart trees, HTML emails, and `.eml` uploads), evaluates multiple ML models rigorously without data leakage, explains predictions clearly, and presents real metrics inside a modern web interface.

---

## 2. Objectives

1. Ingest, parse, sanitize, and deduplicate genuine public email corpora (SpamAssassin Public Corpus + Enron-Spam external benchmark).
2. Build a consistent, reusable RFC-2822 email parser and text preprocessing pipeline shared across training and live inference.
3. Extract word-level (unigram/bigram) and character-level (`char_wb` 3–4 gram) TF-IDF features strictly inside training folds to prevent data leakage.
4. Train, tune, cross-validate, and fairly compare four ML algorithms using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrices.
5. Select and serialize the best-performing model with explicit justification focused on minimizing False Positives.
6. Deliver a multi-page cybersecurity-themed Streamlit dashboard with live text / `.eml` analysis and per-email explainability.
7. Verify correctness with an automated Pytest suite.

---

## 3. Existing System vs. Proposed System

| Aspect | Existing / Naive Approaches | Proposed System (SmartMail AI) |
| :--- | :--- | :--- |
| **Detection Logic** | Static keyword rules or single basic classifier | Four-model benchmark with domain-weighted selection |
| **Dataset Quality** | Often substituted with SMS spam datasets | Genuine RFC-2822 email corpus (SpamAssassin) + Enron external benchmark |
| **HTML & MIME Handling** | Ignores MIME structure or fails on HTML spam | Full `email.parser` + BeautifulSoup sanitization (no script execution) |
| **Explainability** | Opaque binary label only | Exact per-token contribution weights + diverging Plotly breakdown |
| **Privacy & Cost** | Relies on external cloud APIs | 100% local execution via Joblib & Scikit-learn |

---

## 4. Research Motivation and Limitations

- **Motivation:** High-dimensional sparse TF-IDF representations paired with regularized linear classifiers offer rapid training, low memory footprint, deterministic local inference, and native feature-weight interpretability—making them ideal for transparent email classification studies.
- **Limitations:**
  1. The SpamAssassin corpus dates from 2002–2005, so modern SaaS notifications, crypto scams, and contemporary spear-phishing templates are underrepresented.
  2. Legitimate messages in SpamAssassin lean toward technical/Apache mailing lists and early-2000s newsletters.
  3. Cross-domain evaluation on Enron-Spam demonstrates domain shift (`F1: 66.77%` for LinearSVC, `70.23%` for Multinomial NB), confirming that classifiers trained on one domain should be re-calibrated before deployment in another.
  4. Text-only classification is a prototype layer and does not inspect SPF/DKIM/DMARC authentication, sender IP reputation, DNS records, or attachment malware payloads.

---

## 5. Dataset Details & Attribution

### Primary Dataset: Apache SpamAssassin Public Corpus
- **Source:** [https://spamassassin.apache.org/old/publiccorpus/](https://spamassassin.apache.org/old/publiccorpus/)
- **Attribution:** Apache SpamAssassin Project (2002–2005 Public Corpus)
- **Archives Used:** `20030228_easy_ham.tar.bz2`, `20030228_easy_ham_2.tar.bz2`, `20030228_hard_ham.tar.bz2`, `20030228_spam.tar.bz2`, `20050311_spam_2.tar.bz2`
- **Processing Summary:**
  - Raw files scanned (excluding `cmds` index scripts): `6,046`
  - Exact text duplicates removed via SHA-256 hash: `179`
  - Missing labels/values detected: `0`
  - **Final deduplicated records:** **`5,867`**
    - **Legitimate (`NOT SPAM`, label `0`):** `4,107` (`70.0%`) — `easy_ham` (`2,471`), `easy_ham_2` (`1,388`), `hard_ham` (`248`)
    - **Spam (`SPAM`, label `1`):** `1,760` (`30.0%`) — `spam_2` (`1,285`), `spam` (`475`)
  - HTML-containing emails parsed: `1,124`
  - Mean / Median cleaned word count: `298.41` / `158.0` words

### External Validation Dataset: Enron-Spam (Preprocessed)
- **Source:** [https://www2.aueb.gr/users/ion/data/enron-spam/preprocessed/](https://www2.aueb.gr/users/ion/data/enron-spam/preprocessed/) (`enron1.tar.gz`, `enron2.tar.gz`, `enron3.tar.gz`)
- **Attribution:** Ion Androutsopoulos, Vangelis Metsis, Georgios Paliouras (AUEB)
- **Records Evaluated:** `15,776` (`4,452` spam, `11,324` ham)
- **Format Handling:** Because preprocessed Enron files contain pre-tokenized plain text without raw RFC-2822 headers or MIME HTML trees, they are **never blindly merged** into training and are evaluated separately as an external cross-domain generalization test.

---

## 6. System Architecture

```
Email detection/
├── assets/
│   ├── logo.png                   # Custom SmartMail AI emblem
│   └── styles.css                 # Midnight-navy glassmorphism UI styling
├── data/
│   ├── raw/                       # Downloaded SpamAssassin & Enron archives
│   └── processed/                 # Deduplicated CSVs & dataset_stats.json
├── models/                        # Serialized Joblib pipelines & evaluation JSONs
├── src/
│   ├── config.py                  # Paths, constants, dataset URLs, security limits
│   ├── email_parser.py            # Safe RFC-2822, MIME, and HTML parsing
│   ├── preprocessing.py           # Consistent cleaning, token normalization, redaction
│   ├── data_loader.py             # Dataset download, extraction, deduplication
│   ├── feature_extraction.py      # Unfitted word + char TF-IDF builders
│   ├── train_model.py             # Stratified split, 5-fold CV tuning, training
│   ├── evaluate_model.py          # Metrics & redacted test error extraction
│   ├── model_comparison.py        # Domain-weighted model ranking & selection
│   └── predict.py                 # Inference + per-email feature explainability
├── utils/
│   ├── metrics.py                 # Accuracy, Precision, Recall, F1, ROC-AUC, CM
│   └── visualization.py           # Interactive dark-themed Plotly charts
├── tests/
│   ├── test_preprocessing.py      # Parser, HTML sanitization & cleaning tests
│   ├── test_training.py           # Comparison & artifact validation tests
│   └── test_prediction.py         # End-to-end scenario & .eml upload tests
├── app.py                         # 7-page Streamlit application
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 7. Preprocessing & TF-IDF Methodology

1. **Email Parsing (`src/email_parser.py`):** Safely decodes RFC-2047 headers (`Subject`), walks MIME multipart trees (`text/plain` and `text/html`), strips `<script>` / `<style>` tags via BeautifulSoup without executing code, and ignores binary attachments.
2. **Text Normalization (`src/preprocessing.py`):** Lowercases text and converts high-signal structures into explicit semantic tokens (`url_token`, `email_token`, `currency_token`, `num_token`, `exclaim_token`, `question_token`) so punctuation emphasis and obfuscated patterns remain learnable.
3. **TF-IDF Feature Extraction (`src/feature_extraction.py`):**
   - **Word TF-IDF:** Unigrams & bigrams `(1, 2)`, `max_features=25000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`.
   - **Character TF-IDF (for Logistic Regression & LinearSVC):** `char_wb` `(3, 4)` n-grams, `max_features=8000`, `min_df=5`, capturing subword obfuscation.
   - **Anti-Leakage Guarantee:** Vectorizers are fitted exclusively inside training CV folds and on the `80%` training split (`4,693` emails), never on the `20%` held-out test set (`1,174` emails).

---

## 8. Algorithms Trained & Evaluation Results

All four models were evaluated on the exact same stratified test split (`1,174` emails: `352` SPAM, `822` NOT SPAM, `random_state=42`) after 5-fold stratified cross-validation tuning on the training split (`4,693` emails: `1,408` SPAM, `3,285` NOT SPAM).

### Primary Held-Out Test Results (SpamAssassin Public Corpus)

| Model | Best Params | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV F1 | FP | FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LinearSVC** *(Selected)* | `C=1.0` | **99.06%** | **98.30%** | 98.58% | **98.44%** | **0.9994** | **98.08% ± 0.69%** | **6** | 5 |
| Logistic Regression | `C=2.5` | 98.98% | 97.75% | **98.86%** | 98.31% | 0.9989 | 97.48% ± 0.95% | 8 | **4** |
| Multinomial Naive Bayes | `alpha=0.1` | 98.21% | 97.42% | 96.59% | 97.00% | 0.9979 | 96.91% ± 0.89% | 9 | 12 |
| Random Forest | `n_estimators=200, max_depth=None` | 97.96% | 97.13% | 96.02% | 96.57% | 0.9978 | 96.27% ± 0.72% | 10 | 14 |

### External Cross-Domain Validation (15,776 Enron-Spam Emails)

| Model (Trained on SpamAssassin) | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | 82.82% | 68.73% | 71.79% | 70.23% | 0.8750 |
| LinearSVC | 77.00% | 56.36% | 81.90% | 66.77% | 0.8682 |
| Logistic Regression | 76.84% | 56.27% | 80.53% | 66.25% | 0.8664 |
| Random Forest | 76.69% | 56.71% | 73.58% | 64.05% | 0.8214 |

### Final Model Selection Justification
Using the domain-weighted selection score (`0.50 × F1 + 0.35 × Precision + 0.15 × Recall`) designed to penalize False Positives (legitimate emails wrongly flagged as spam), **LinearSVC** ranked first (`0.98412`) with the highest test Accuracy (`99.06%`), highest Precision (`98.30%`), highest F1-score (`98.44%`), highest ROC-AUC (`0.9994`), and the fewest False Positives (`6` out of `822` legitimate emails, `0.73%` FPR).

---

## 9. Application Features (7 Pages)

1. **Home Dashboard:** Animated hero branding, live corpus & best-model KPIs, F1 & class distribution charts, and quick-navigation cards.
2. **Email Analyzer:** Analyze pasted text or safely upload `.eml` files (<= 2 MB), switch between any of the 4 trained models, try built-in sample messages, and inspect per-email positive/negative feature attributions.
3. **Model Comparison:** Full comparison table, plain-language metric guide, grouped/individual metric charts, interactive confusion matrices, and Enron external validation results.
4. **Dataset Explorer:** Corpus stats, subset breakdown (`easy_ham`, `easy_ham_2`, `hard_ham`, `spam`, `spam_2`), searchable privacy-redacted records, and dataset limitations.
5. **How It Works:** Visual 7-stage pipeline walkthrough from raw email ingestion to explainable inference.
6. **About Project:** Problem statement, objectives, methodology, applications, and scope limitations.
7. **Project Insights:** Top global spam vs. legitimate terms and real redacted False Positive / False Negative test examples.

---

## 10. Installation & Execution (Windows)

```powershell
# 1. Navigate to the project folder
cd "c:\Users\Hp\OneDrive\Desktop\Email detection"

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Download datasets (if not cached), preprocess, train & evaluate all 4 models
python -m src.train_model

# 4. Run automated unit & integration tests
pytest -v

# 5. Launch the Streamlit web application
streamlit run app.py
```

*(Note: Internet access is required only on the first run of `python -m src.train_model` to download the SpamAssassin and Enron-Spam archives. If automatic download fails, download the `.tar.bz2` archives from [SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/) into `data/raw/spamassassin/` and extract them into `easy_ham`, `easy_ham_2`, `hard_ham`, `spam`, and `spam_2` subdirectories.)*

---

## 11. Screenshots

Run `streamlit run app.py` and capture screenshots of the **Home Dashboard**, **Email Analyzer (SPAM & NOT SPAM explanations)**, **Model Comparison**, and **Project Insights** pages into a `docs/screenshots/` folder before publishing to GitHub.

---

## 12. Future Scope

- Incorporate header/authentication signal features (SPF, DKIM, DMARC, URL domain age) when deployed alongside a mail server.
- Calibrate decision scores via `CalibratedClassifierCV` (Platt scaling) for LinearSVC probability calibration.
- Fine-tune compact transformer encoders (e.g., DistilBERT) on modern phishing corpora and compare latency vs. TF-IDF linear baselines.
- Add incremental active learning feedback (user-confirmed corrections) without storing sensitive PII.

---

## 13. References

1. Apache SpamAssassin Public Corpus: [https://spamassassin.apache.org/old/publiccorpus/](https://spamassassin.apache.org/old/publiccorpus/)
2. Metsis, V., Androutsopoulos, I., & Paliouras, G. (2006). *Spam Filtering with Naive Bayes – Which Naive Bayes?* CEAS 2006 (Enron-Spam Dataset).
3. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.
4. Streamlit Documentation: [https://docs.streamlit.io/](https://docs.streamlit.io/)
5. Plotly Python Open Source Graphing Library: [https://plotly.com/python/](https://plotly.com/python/)
