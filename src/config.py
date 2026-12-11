"""Central configuration and path constants for SmartMail AI."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SPAMASSASSIN_RAW_DIR = RAW_DATA_DIR / "spamassassin"
ENRON_RAW_DIR = RAW_DATA_DIR / "enron"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "spamassassin_processed.csv"
ENRON_VALIDATION_PATH = PROCESSED_DATA_DIR / "enron_validation.csv"
DATASET_STATS_PATH = PROCESSED_DATA_DIR / "dataset_stats.json"
MODEL_METRICS_PATH = MODELS_DIR / "evaluation_results.json"
MODEL_METADATA_PATH = MODELS_DIR / "training_metadata.json"

RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Security limits for uploaded .eml files and text input
MAX_EML_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_EMAIL_TEXT_CHARS = 100_000

# SpamAssassin Public Corpus (official Apache archive)
SPAMASSASSIN_BASE_URL = "https://spamassassin.apache.org/old/publiccorpus/"
SPAMASSASSIN_ARCHIVES = [
    {"filename": "20030228_easy_ham.tar.bz2", "label": 0, "subset": "easy_ham"},
    {"filename": "20030228_easy_ham_2.tar.bz2", "label": 0, "subset": "easy_ham_2"},
    {"filename": "20030228_hard_ham.tar.bz2", "label": 0, "subset": "hard_ham"},
    {"filename": "20030228_spam.tar.bz2", "label": 1, "subset": "spam"},
    {"filename": "20050311_spam_2.tar.bz2", "label": 1, "subset": "spam_2"},
]

# Enron-Spam Corpus (Ion Androutsopoulos, AUEB) for external cross-domain validation
ENRON_BASE_URL = "https://www2.aueb.gr/users/ion/data/enron-spam/preprocessed/"
ENRON_ARCHIVES = [
    {"filename": "enron1.tar.gz", "subset": "enron1"},
    {"filename": "enron2.tar.gz", "subset": "enron2"},
    {"filename": "enron3.tar.gz", "subset": "enron3"},
]

MODEL_FILES = {
    "Multinomial Naive Bayes": "multinomial_nb_pipeline.joblib",
    "Logistic Regression": "logistic_regression_pipeline.joblib",
    "Random Forest": "random_forest_pipeline.joblib",
    "LinearSVC": "linear_svc_pipeline.joblib",
}

BEST_MODEL_FILE = "best_model_pipeline.joblib"
