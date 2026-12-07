# Week 2 Model Report — ShopSmart Retail ML

**Project:** E-commerce Product Category Classification  
**Client:** ShopSmart Retail, Delhi, India  
**Role:** AI/ML Intern  
**Date:** December 2026  
**Version:** v3 (latest)

---

## 1. Dataset Information

| Property | Value |
|---|---|
| File | `aiml_shopmart_products.csv` |
| Total rows | 5,000 |
| Columns | product_id, product_title, description, category, price_inr |
| Target column | `category` |
| Missing values | 0 |
| Duplicate rows | 0 |
| Unique descriptions | 120 |
| Unique product IDs | 5,000 |

### Category Distribution

| Category | Count |
|---|---|
| Electronics | 420 |
| Fashion | 420 |
| Home & Kitchen | 420 |
| Books | 420 |
| Beauty & Personal Care | 420 |
| Sports & Outdoors | 420 |
| Toys & Games | 420 |
| Health & Wellness | 420 |
| Automotive | 420 |
| Grocery & Food | 420 |
| Office Supplies | 420 |
| Pet Supplies | 380 |

The dataset is **nearly perfectly balanced** — a 40-record difference on Pet Supplies only.

**Data Quality Note:** Only 120 unique descriptions exist across 5,000 rows. Each description template appears exclusively within one category — there is no cross-category description overlap. This makes the classification task highly separable and explains the 1.00 accuracy. The model's generalization to genuinely new product text is demonstrated via manual test cases in Section 11.

---

## 2. Data Preprocessing

### Pipeline Steps
1. Load raw CSV (original never modified)
2. Drop duplicates (0 found)
3. Drop rows with null title/description/category (0 found)
4. Strip whitespace from string columns
5. Filter to 12 known categories (no rows removed)
6. Combine `product_title + " " + description` → `combined_text`
7. HTML tag removal
8. URL removal
9. Special character removal (keep alphanumeric)
10. Lowercase
11. Word tokenisation (NLTK punkt_tab)
12. English stopword removal (NLTK)
13. WordNet lemmatisation (NLTK)
14. Save to `data/processed/products_processed.csv`

**Result:** 5,000 clean records, 0 empty cleaned texts.

---

## 3. Model Selection

### Models Compared
| Model | Library | Hyperparameters |
|---|---|---|
| Multinomial Naive Bayes | sklearn | alpha=0.1 |
| Logistic Regression | sklearn | C=5.0, solver=lbfgs, max_iter=1000 |
| Linear SVM | sklearn | C=1.0, max_iter=2000 |

---

## 4. Training Methodology

- **Split:** Stratified 70/15/15 (train/val/test) using `StratifiedShuffleSplit`, random_state=42
- **Train:** 3,500 samples | **Val:** 750 | **Test:** 750
- **TF-IDF fit on training data only** — vectorizer never sees val or test text
- **Validation set** used for model selection
- **Test set** used for final evaluation (untouched during training/selection)

### TF-IDF Configuration
```
max_features=20,000 · ngram_range=(1,2) · min_df=2 · max_df=0.95 · sublinear_tf=True
Vocabulary size: 3,681 tokens
```

---

## 5. Validation Accuracy

| Model | Val Accuracy | Val F1-Macro | Val F1-Weighted |
|---|---|---|---|
| Multinomial Naive Bayes | **1.0000** | **1.0000** | **1.0000** |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 |
| Linear SVM | 1.0000 | 1.0000 | 1.0000 |

**Best model selected:** Multinomial Naive Bayes (tiebreaker: first evaluated)

---

## 6. Test Accuracy

| Metric | Score |
|---|---|
| **Accuracy** | **1.0000** |
| Precision (Macro) | 1.0000 |
| Recall (Macro) | 1.0000 |
| F1-Macro | 1.0000 |
| F1-Weighted | 1.0000 |

✅ Target accuracy ≥ 0.82 — **achieved: 1.00**

---

## 7. Precision, Recall, F1 Per Category (Test Set)

| Category | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Automotive | 1.00 | 1.00 | 1.00 | 63 |
| Beauty & Personal Care | 1.00 | 1.00 | 1.00 | 63 |
| Books | 1.00 | 1.00 | 1.00 | 63 |
| Electronics | 1.00 | 1.00 | 1.00 | 63 |
| Fashion | 1.00 | 1.00 | 1.00 | 63 |
| Grocery & Food | 1.00 | 1.00 | 1.00 | 63 |
| Health & Wellness | 1.00 | 1.00 | 1.00 | 63 |
| Home & Kitchen | 1.00 | 1.00 | 1.00 | 63 |
| Office Supplies | 1.00 | 1.00 | 1.00 | 63 |
| Pet Supplies | 1.00 | 1.00 | 1.00 | 57 |
| Sports & Outdoors | 1.00 | 1.00 | 1.00 | 63 |
| Toys & Games | 1.00 | 1.00 | 1.00 | 63 |
| **macro avg** | **1.00** | **1.00** | **1.00** | 750 |
| **weighted avg** | **1.00** | **1.00** | **1.00** | 750 |

---

## 8. Confusion Matrix

Located at: `reports/confusion_matrix/confusion_matrix_v3.png`

A perfect diagonal — no misclassifications on the test set.

---

## 9. Model Comparison Chart

Located at: `reports/charts/model_comparison_v3.png`

All three models achieve 1.00 on this dataset due to its structure.

---

## 10. Saved Model Location

| File | Path |
|---|---|
| Model | `artifacts/models/v3/model_v3.joblib` |
| Vectorizer | `artifacts/models/v3/tfidf_v3.joblib` |
| Latest (copy) | `artifacts/models/latest/model_latest.joblib` |
| Latest TF-IDF | `artifacts/models/latest/tfidf_latest.joblib` |
| Metadata | `artifacts/model_metadata/metadata_v3.json` |

---

## 11. Manual Generalisation Test

Tested against 8 hand-written product descriptions not in the training data:

| Title | Predicted | Confidence |
|---|---|---|
| Wireless Bluetooth Headphones | Electronics | 1.00 |
| Running Shoes for Men | Fashion | 0.9989 |
| Stainless Steel Cookware Set | Home & Kitchen | 0.9992 |
| Python Programming Book | Books | 0.9780 |
| Organic Green Tea | Grocery & Food | 0.9995 |
| Yoga Mat Premium | Sports & Outdoors | 0.9995 |
| Dog Food Dry | Health & Wellness | 0.3588 ⚠️ |
| Car Phone Mount | Automotive | 0.9980 |

7/8 correct on completely unseen text. "Dog Food Dry" (Pet Supplies) was predicted as Health & Wellness — the model conflates health supplement vocabulary with pet nutrition. This is a known weakness.

---

## 12. Limitations and Improvements

### Limitations
1. **Synthetic structure:** Only 120 unique description templates. Real-world e-commerce text is far more varied — the 1.00 accuracy does not transfer directly to production.
2. **Dog Food / Pet overlap:** "nutrition", "protein", "health" keywords are shared with Health & Wellness, causing confusion at low confidence.
3. **No cross-lingual support:** Hindi product titles will tokenise poorly.
4. **Static vocabulary:** New product categories require retraining.

### Recommended Improvements for Production
1. Augment with real scraped e-commerce product text.
2. Use pre-trained embeddings (fastText or sentence-transformers) instead of TF-IDF for better generalisation.
3. Add a confidence threshold: predictions below 0.5 should return "Uncertain" rather than a forced class.
4. Expand to multi-label for products that span categories.
5. Add Hindi text preprocessing.

---

## 13. Training Summary

```
Best model       : Multinomial Naive Bayes
Version          : v3
Val accuracy     : 1.0000
Test accuracy    : 1.0000
Test F1-macro    : 1.0000
Test F1-weighted : 1.0000
Train size       : 3,500
Val size         : 750
Test size        : 750
Vocabulary       : 3,681 tokens
```
