# API Documentation — ShopSmart Retail ML

**Base URL:** `http://127.0.0.1:5000`

---

## Prediction

### POST /api/predict

Predict the category for a product.

**Request Body**
```json
{
  "title": "Wireless Bluetooth Headphones",
  "description": "30-hour battery life with active noise cancellation"
}
```

**Response 200**
```json
{
  "success": true,
  "result": {
    "id": 1,
    "predicted_category": "Electronics",
    "confidence": 0.9962,
    "confidence_pct": 99.62,
    "top3": [
      { "category": "Electronics",    "confidence": 0.9962 },
      { "category": "Home & Kitchen", "confidence": 0.0021 },
      { "category": "Automotive",     "confidence": 0.0017 }
    ],
    "version": "latest",
    "input_title": "Wireless Bluetooth Headphones",
    "input_description": "30-hour battery life with active noise cancellation",
    "timestamp": "2026-12-07T13:09:58.123456"
  }
}
```

**Response 400** — empty input
```json
{ "error": "title or description is required" }
```

---

## Prediction History

### GET /api/history

Returns all predictions, most recent first.

**Response 200**
```json
{
  "history": [ { ... }, { ... } ],
  "count": 5
}
```

### DELETE /api/history

Clears all history.

### DELETE /api/history/{id}

Deletes one prediction by ID.

---

## Model Management

### GET /api/model/metadata?version=latest

Returns full metadata for a version.

**Query param:** `version` (default: `latest`)

**Response 200**
```json
{
  "version": "v3",
  "model_name": "naive_bayes",
  "training_date": "2026-12-07T13:00:00",
  "train_size": 3500,
  "val_size": 750,
  "test_size": 750,
  "categories": [ "Electronics", "Fashion", ... ],
  "val_metrics": { "accuracy": 1.0, "f1_macro": 1.0, "f1_weighted": 1.0 },
  "test_metrics": {
    "accuracy": 1.0,
    "precision_macro": 1.0,
    "recall_macro": 1.0,
    "f1_macro": 1.0,
    "f1_weighted": 1.0,
    "classification_report": { ... },
    "confusion_matrix": [ ... ]
  },
  "model_comparison": { "naive_bayes": { ... }, "logistic_regression": { ... }, "linear_svm": { ... } }
}
```

### GET /api/model/versions

Returns list of saved versions.

**Response 200**
```json
{ "versions": ["v1", "v2", "v3"] }
```

### GET /api/model/all_versions

Summary of all versions for the version history table.

### GET /api/model/compare?v1=v1&v2=v2

Side-by-side comparison of two versions.

### POST /api/model/train

Triggers background retraining. Returns immediately.

**Response 202**
```json
{ "status": "started", "message": "Training running in background." }
```

### GET /api/model/training_status

Poll training progress.

**Response 200**
```json
{
  "is_training": false,
  "status": "completed",
  "message": "Training complete. Version: v4",
  "version": "v4",
  "started_at": "...",
  "finished_at": "...",
  "result": { "version": "v4", "best_model": "naive_bayes", "test_accuracy": 1.0 }
}
```

---

## Dashboard

### GET /api/dashboard/stats

All KPI data for the dashboard page.

### GET /api/dashboard/confusion_matrix_image

Returns the latest confusion matrix PNG.

---

## CSV Upload

### POST /api/upload_csv

Upload a new dataset CSV for retraining.

**Form data:** `file` — a CSV file

**Required columns:** `product_title`, `description`, `category`

**Response 200**
```json
{ "success": true, "rows": 5000, "columns": ["product_title", "description", ...], "message": "CSV uploaded: 5000 rows" }
```

**Response 400** — missing columns
```json
{ "error": "Missing required columns: {'category'}", "found_columns": ["title", "desc"] }
```

---

## Health

### GET /health

```json
{ "status": "ok", "service": "ShopSmart Retail ML" }
```
