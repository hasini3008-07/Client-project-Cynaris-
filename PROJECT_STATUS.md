# PROJECT_STATUS.md — ShopSmart Retail ML

**Last Updated:** December 2026  
**Current Phase:** All 4 weeks complete

---

## Week 1 — Data Preparation ✅

- [x] Loaded `aiml_shopmart_products.csv` — 5,000 rows × 5 columns
- [x] Verified 12 categories, 0 missing values, 0 duplicates
- [x] Cleaned data (strip whitespace, filter known categories)
- [x] Combined title + description
- [x] NLP preprocessing: HTML strip, lowercase, stopwords, lemmatise
- [x] Saved `data/processed/products_processed.csv`
- [x] Generated category distribution chart

## Week 2 — Model Training ✅

- [x] TF-IDF (20k features, 1-2 ngrams, fit on train only)
- [x] Stratified 70/15/15 split
- [x] Trained Multinomial Naive Bayes, Logistic Regression, Linear SVM
- [x] Selected best on validation accuracy
- [x] Evaluated on untouched test set
- [x] Test accuracy: **1.0000** (target ≥ 0.82)
- [x] Saved model artifacts to `artifacts/models/v3/`
- [x] Generated confusion matrix, model comparison, per-class charts
- [x] Saved `reports/week2_model_report.md`

## Week 3 — Flask Web Application ✅

- [x] Flask app factory with CORS
- [x] Routes: Home, Dashboard, Prediction, Evaluation
- [x] Prediction API: single product, top-3 confidence
- [x] Prediction history (JSON persistence, editable/deletable)
- [x] Dashboard with Chart.js (category distribution, model comparison, per-class metrics)
- [x] Confusion matrix image endpoint
- [x] Model retraining API (async background thread)
- [x] Training status polling endpoint
- [x] CSV upload endpoint with column validation

## Week 4 — Integration & Testing ✅

- [x] 42 unit tests — all passing
- [x] Tests cover: preprocessing, model loading, all 12 category predictions, API endpoints
- [x] 4 Jupyter notebooks (01–04)
- [x] README.md, week2_model_report.md, PROJECT_STATUS.md, MODEL_CARD.md, API_DOCUMENTATION.md
- [x] SUBMISSION_SUMMARY.md
- [x] requirements.txt
- [x] .env.example, .gitignore
- [x] /api/model/ecommerce_tests endpoint (serves aiml_ecommerce_tests.json with schema note)

---

## Active Model

| Property | Value |
|---|---|
| Version | v3 |
| Algorithm | Multinomial Naive Bayes |
| Test Accuracy | 1.0000 |
| F1-Macro | 1.0000 |
| Vocab Size | 3,681 |

---

## Known Issues / Limitations

1. Dataset has only 120 unique descriptions (synthetic structure) — real-world accuracy will be lower
2. "Pet Supplies" vocabulary overlaps with "Health & Wellness" at low confidence
3. No Hindi text support
