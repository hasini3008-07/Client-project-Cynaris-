"""
Central configuration for ShopSmart Retail ML Pipeline.
All paths, model hyperparameters, and pipeline constants live here.
"""
import os

# ── Paths ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_RAW_DIR        = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR  = os.path.join(BASE_DIR, "data", "processed")
DATA_VALIDATION_DIR = os.path.join(BASE_DIR, "data", "validation")

ARTIFACTS_DIR        = os.path.join(BASE_DIR, "artifacts")
MODELS_DIR           = os.path.join(ARTIFACTS_DIR, "models")
VECTORIZERS_DIR      = os.path.join(ARTIFACTS_DIR, "vectorizers")
MODEL_METADATA_DIR   = os.path.join(ARTIFACTS_DIR, "model_metadata")

REPORTS_DIR          = os.path.join(BASE_DIR, "reports")
LOGS_DIR             = os.path.join(BASE_DIR, "logs")

# ── Dataset files ────────────────────────────────────────────────────────
PRODUCTS_CSV  = os.path.join(DATA_RAW_DIR, "aiml_shopmart_products.csv")
REVIEWS_CSV   = os.path.join(DATA_RAW_DIR, "aiml_product_reviews.csv")
TESTS_JSON    = os.path.join(DATA_RAW_DIR, "aiml_ecommerce_tests.json")

PROCESSED_CSV = os.path.join(DATA_PROCESSED_DIR, "products_processed.csv")

# ── Column names (verified from actual dataset) ──────────────────────────
COL_PRODUCT_ID    = "product_id"
COL_TITLE         = "product_title"
COL_DESCRIPTION   = "description"
COL_CATEGORY      = "category"
COL_PRICE         = "price_inr"
COL_COMBINED_TEXT = "combined_text"      # created during preprocessing
COL_CLEANED_TEXT  = "cleaned_text"       # created during preprocessing

# ── 12 Categories (verified from actual dataset) ─────────────────────────
CATEGORIES = [
    "Electronics",
    "Fashion",
    "Home & Kitchen",
    "Books",
    "Beauty & Personal Care",
    "Sports & Outdoors",
    "Toys & Games",
    "Health & Wellness",
    "Automotive",
    "Grocery & Food",
    "Office Supplies",
    "Pet Supplies",
]

# ── Train / Val / Test split ─────────────────────────────────────────────
TEST_SIZE       = 0.15   # 15 % held-out test set
VALIDATION_SIZE = 0.15   # 15 % of remaining for validation
RANDOM_STATE    = 42

# ── TF-IDF parameters ────────────────────────────────────────────────────
TFIDF_MAX_FEATURES  = 20000
TFIDF_NGRAM_RANGE   = (1, 2)
TFIDF_MIN_DF        = 2
TFIDF_MAX_DF        = 0.95
TFIDF_SUBLINEAR_TF  = True

# ── Model hyperparameters ────────────────────────────────────────────────
NB_ALPHA            = 0.1       # Multinomial Naive Bayes smoothing
LR_C                = 5.0       # Logistic Regression inverse regularisation
LR_MAX_ITER         = 1000
LR_SOLVER           = "lbfgs"
SVM_C               = 1.0
SVM_MAX_ITER        = 2000

# ── Acceptance threshold ─────────────────────────────────────────────────
MIN_ACCURACY        = 0.82

# ── Flask ────────────────────────────────────────────────────────────────
FLASK_HOST          = "0.0.0.0"
FLASK_PORT          = 5000
FLASK_DEBUG         = False
SECRET_KEY          = "shopsmart-secret-key-change-in-prod"

# ── Logging ──────────────────────────────────────────────────────────────
LOG_LEVEL           = "INFO"
LOG_FORMAT          = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT     = "%Y-%m-%d %H:%M:%S"
