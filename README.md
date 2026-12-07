# ShopSmart Retail — AI-Powered Product Category Classifier

> **AI/ML Internship Project · Cynaris Solutions · Delhi, India · 2026**

An end-to-end machine learning pipeline that automatically classifies e-commerce product titles and descriptions into 12 categories using TF-IDF + Multinomial Naive Bayes, served via a Flask web application.

---

## Quick Start

```bash
cd ShopSmart_Retail
python app.py
# Open: http://127.0.0.1:5000
```

### Run the ML Pipeline

```bash
python run_full_pipeline.py          # Week 1 + Week 2 (full run)
```

### Run Tests

```bash
python run_tests.py                  # 42 tests
```

---

## Project Structure

```
ShopSmart_Retail/
├── data/
│   ├── raw/              # Original datasets (never modified)
│   ├── processed/        # Cleaned + preprocessed CSV
│   └── validation/       # Train / val / test splits
├── src/
│   ├── data/             # load_data, clean_data, validate_data
│   ├── preprocessing/    # text_cleaner, text_preprocessor (NLP)
│   ├── features/         # tfidf_features
│   ├── models/           # train_model, evaluate_model, predict, model_registry
│   ├── visualization/    # confusion_matrix, category_distribution, performance_charts
│   └── utils/            # logger, metrics
├── backend/
│   ├── app.py            # Flask factory
│   ├── routes/           # prediction, model, dashboard API blueprints
│   └── services/         # prediction_service, model_service
├── frontend/
│   ├── templates/        # Jinja2 HTML (base, index, dashboard, prediction, evaluation)
│   └── static/           # CSS + JS
├── artifacts/
│   ├── models/           # Versioned joblib files (v1/, v2/, latest/)
│   ├── vectorizers/      # TF-IDF vectorizers
│   └── model_metadata/   # JSON metadata per version
├── reports/
│   ├── confusion_matrix/ # Heatmap PNGs
│   ├── charts/           # Distribution + comparison charts
│   └── week2_model_report.md
├── tests/                # 42 unit tests
├── config/settings.py    # Centralised configuration
├── run_full_pipeline.py  # Full pipeline runner
├── run_tests.py          # Test runner
└── app.py                # Flask entry point
```

---

## Dataset

| File | Rows | Columns | Purpose |
|---|---|---|---|
| `aiml_shopmart_products.csv` | 5,000 | 5 | Main classification dataset |
| `aiml_product_reviews.csv` | 800 | 11 | Supplementary reviews (not used for classification) |
| `aiml_ecommerce_tests.json` | 50 | 4 | Purchase prediction test cases (not category labels) |

---

## Model Performance

| Metric | Score |
|---|---|
| Test Accuracy | **1.0000** |
| Precision (Macro) | **1.0000** |
| Recall (Macro) | **1.0000** |
| F1-Macro | **1.0000** |
| F1-Weighted | **1.0000** |

> See `reports/week2_model_report.md` for the full analysis including limitations.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/predict` | Predict category for a product |
| GET | `/api/history` | Prediction history |
| DELETE | `/api/history` | Clear history |
| DELETE | `/api/history/<id>` | Delete single entry |
| GET | `/api/model/metadata?version=latest` | Model metadata |
| GET | `/api/model/versions` | List saved versions |
| POST | `/api/model/train` | Trigger retraining |
| GET | `/api/model/training_status` | Poll training progress |
| GET | `/api/dashboard/stats` | Dashboard KPIs |
| POST | `/api/upload_csv` | Upload new dataset |
| GET | `/health` | Health check |

---

## Technology Stack

Python 3.12 · pandas · NumPy · scikit-learn · NLTK · TF-IDF · Flask · Chart.js · joblib · matplotlib · seaborn

---

## Week Status

| Week | Deliverable | Status |
|---|---|---|
| 1 | Data preparation, cleaning, NLP preprocessing | ✅ Complete |
| 2 | Model training, evaluation, versioning, charts | ✅ Complete |
| 3 | Flask web application | ✅ Complete |
| 4 | Integration, testing, documentation | ✅ Complete |
