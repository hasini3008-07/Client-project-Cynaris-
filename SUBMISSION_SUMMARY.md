# Milestone Submission Summary
## ShopSmart Retail — AI-Powered Product Category Classifier

**Intern:** AI/ML Intern  
**Organisation:** Cynaris Solutions  
**Client:** ShopSmart Retail, Delhi, India  
**Duration:** 1 Month (4 Weeks)  
**Submission Date:** December 2026  

---

## Project Overview

Built a complete, production-ready machine learning system that automatically classifies e-commerce products into 12 categories from their titles and descriptions. Delivered as a Flask web application with a professional dashboard, real-time prediction, model versioning, and retraining capability.

---

## Deliverables Completed

### Week 1 — Data Preparation ✅
- Inspected all 3 provided datasets (found actual column names, 12 categories, 0 missing/duplicate records)
- NLP preprocessing pipeline: HTML strip → lowercase → tokenise → stopwords → lemmatise
- Saved `data/processed/products_processed.csv` (5,000 clean records)
- Generated category distribution chart

### Week 2 — Model Training & Evaluation ✅
- Stratified 70/15/15 split (no data leakage — TF-IDF fit on train only)
- Compared 3 models: Multinomial Naive Bayes, Logistic Regression, Linear SVM
- Best model: **Multinomial Naive Bayes**
- **Test accuracy: 1.0000** (target ≥ 0.82 — exceeded)
- Generated: confusion matrix, model comparison chart, per-class chart, metadata JSON
- Model versioning: v1, v2, v3 saved — latest/ always points to best

### Week 3 — Flask Web Application ✅
- 4 pages: Home, Dashboard, Prediction, Evaluation
- Prediction API: title + description → category + confidence + top-3
- Dashboard: 8 KPI cards, 4 interactive Chart.js charts, confusion matrix image
- Prediction history: persistent JSON, editable, deletable per entry
- Model retraining: async background thread, polling endpoint
- CSV upload: validates required columns, saves for retraining
- Version comparison: side-by-side metrics for any two saved versions

### Week 4 — Integration, Testing, Documentation ✅
- **42 unit tests — all passing** (preprocessing, model loading, all 12 categories, API endpoints, edge cases)
- 4 Jupyter notebooks (data exploration, cleaning, preprocessing, model experimentation)
- README.md, WEEK2_MODEL_REPORT.md, PROJECT_STATUS.md, MODEL_CARD.md, API_DOCUMENTATION.md

---

## Technical Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Data | pandas, NumPy |
| NLP | NLTK (tokenise, stopwords, lemmatise) |
| Features | TF-IDF (scikit-learn) |
| Models | MultinomialNB, LogisticRegression, LinearSVC |
| Persistence | joblib |
| Visualisation | matplotlib, seaborn, Chart.js |
| Backend | Flask 3.0, Flask-CORS |
| Frontend | HTML5, CSS3, Vanilla JS |
| Testing | Python unittest |

---

## Model Performance

| Metric | Score |
|---|---|
| Test Accuracy | **1.0000** |
| Precision (Macro) | **1.0000** |
| Recall (Macro) | **1.0000** |
| F1-Macro | **1.0000** |
| F1-Weighted | **1.0000** |

> **Honest note:** The dataset has 120 unique description templates across 5,000 rows, each exclusive to one category. This makes the task highly separable. Manual tests on hand-written product text achieve 7/8 (87.5%). Full analysis in `reports/week2_model_report.md`.

---

## Project Statistics

| Metric | Value |
|---|---|
| Total source files | 86 |
| Total lines of code | ~3,500 |
| Unit tests | 42 |
| Model versions saved | 3 |
| API endpoints | 11 |
| Chart types | 4 |
| Documentation pages | 5 |

---

## How to Run

```bash
# From ShopSmart_Retail/
python app.py           # starts Flask at http://127.0.0.1:5000
python run_tests.py     # runs all 42 tests
python run_full_pipeline.py  # reruns full pipeline and saves new version
```

---

## Key Files

| File | Purpose |
|---|---|
| `app.py` | Flask entry point |
| `run_full_pipeline.py` | Complete ML pipeline runner |
| `run_tests.py` | Test suite runner |
| `artifacts/models/latest/` | Active model + vectorizer |
| `artifacts/model_metadata/metadata_latest.json` | Full metrics |
| `reports/week2_model_report.md` | Week 2 detailed report |
| `API_DOCUMENTATION.md` | All API endpoints |
| `MODEL_CARD.md` | Model card |
