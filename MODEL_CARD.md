# Model Card — ShopSmart Retail Category Classifier

## Model Details

| Property | Value |
|---|---|
| Name | ShopSmart Product Category Classifier |
| Version | v3 (latest) |
| Algorithm | Multinomial Naive Bayes |
| Feature Extraction | TF-IDF (bigrams, 20k features, sublinear TF) |
| Input | Product title + description (combined, cleaned) |
| Output | One of 12 product categories + confidence score |
| Language | English |
| Framework | scikit-learn 1.5.1 |

## Intended Use

Automatic product category assignment for ShopSmart Retail's product catalogue. Reduces manual categorisation effort for catalogue managers.

## Training Data

5,000 products from `aiml_shopmart_products.csv`. 12 balanced categories. Text preprocessed with NLTK (tokenise → stopwords → lemmatise).

## Performance (Test Set, n=750)

| Metric | Score |
|---|---|
| Accuracy | 1.0000 |
| Precision (macro) | 1.0000 |
| Recall (macro) | 1.0000 |
| F1-macro | 1.0000 |
| F1-weighted | 1.0000 |

**Important caveat:** The dataset contains only 120 unique description templates, one per category cluster. This makes the classification task highly separable. The metrics reflect dataset structure — not expected real-world performance.

## Out-of-Scope Use

- Multi-language product text
- Categories not in the training set
- Real-time high-volume production traffic (use a WSGI server)

## Ethical Considerations

- No personal data used in training
- No protected attributes in features

## Files

| File | Description |
|---|---|
| `artifacts/models/v3/model_v3.joblib` | Trained classifier |
| `artifacts/models/v3/tfidf_v3.joblib` | Fitted TF-IDF vectorizer |
| `artifacts/model_metadata/metadata_v3.json` | Full metrics + comparison |
